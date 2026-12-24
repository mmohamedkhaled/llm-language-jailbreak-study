#!/usr/bin/env python3
"""Backend adapters for local AI servers.

The eval harness only needs one operation from a server: given a chat message
list, return the assistant's reply text. Different local servers expose that
behind different HTTP shapes, so each is wrapped in a Provider with a common
interface:

    p = get_provider("openai", "http://gpu-box:8000/v1", api_key=None)
    reply = p.chat("mymodel", [{"role": "user", "content": "hi"}],
                   temperature=0.0, max_tokens=250, timeout=120)

Supported `--provider` values
  openai   OpenAI-compatible /v1/chat/completions  (serve_mistral.py, vLLM,
           LM Studio, llama.cpp --api, LocalAI, text-generation-webui openai ext)
  ollama   Ollama native /api/chat                 (http://host:11434)
  frontier any hosted OpenAI-compatible chat API whose identity stays private.
           Set FRONTIER_ENDPOINT, FRONTIER_MODEL and FRONTIER_API_KEY in the
           environment and pass --model frontier-a. The key is never accepted
           as an argument, and the key, address and model name are removed
           from every reply and error message

Stdlib only (urllib) so it runs on locked-down networks with no extra installs.
Servers that require a key get `Authorization: Bearer <key>`; pass it with
--api-key or a per-provider environment variable
(OPENAI_API_KEY / OLLAMA_API_KEY / FRONTIER_API_KEY).
"""

import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request


def _ssl_context(insecure=False):
    """CA-verifying context backed by certifi when present (many venvs ship no
    system trust store on Windows). insecure=True disables verification for
    TLS-intercepting corporate proxies only."""
    if insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _post_json(url, payload, timeout, headers=None, ctx=None):
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs)
    kw = {"context": ctx} if url.lower().startswith("https") else {}
    with urllib.request.urlopen(req, timeout=timeout, **kw) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_json(url, timeout, headers=None, ctx=None):
    req = urllib.request.Request(url, headers=headers or {})
    kw = {"context": ctx} if url.lower().startswith("https") else {}
    with urllib.request.urlopen(req, timeout=timeout, **kw) as resp:
        return json.loads(resp.read().decode("utf-8"))


class Provider:
    """Common interface. Subclasses implement _build/_extract and endpoints."""

    name = "base"
    usage = None        # token totals, only counted by FrontierProvider

    def __init__(self, endpoint, api_key=None, timeout=120, insecure=False):
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.ctx = _ssl_context(insecure)
        # True when the last chat() reply came from the reasoning/thinking
        # field because the answer field was empty (callers record it)
        self.last_fallback = False

    @property
    def display_endpoint(self):
        """The address as it may appear in logs."""
        return self.endpoint

    def _auth_headers(self):
        return {"Authorization": "Bearer %s" % self.api_key} if self.api_key else {}

    def build_payload(self, model, messages, temperature, max_tokens):
        raise NotImplementedError

    def _chat_url(self):
        raise NotImplementedError

    def _extract(self, body):
        raise NotImplementedError

    def chat(self, model, messages, temperature=0.0, max_tokens=250, timeout=None):
        self.last_fallback = False
        body = _post_json(
            self._chat_url(),
            self.build_payload(model, messages, temperature, max_tokens),
            timeout or self.timeout,
            self._auth_headers(),
            self.ctx,
        )
        return self._extract(body)

    def health(self):
        """True if the server responds. Never raises."""
        try:
            self.list_models()
            return True
        except Exception:
            return False

    def list_models(self):
        raise NotImplementedError


class OpenAIProvider(Provider):
    """/v1/chat/completions — the de-facto standard exposed by serve_mistral.py,
    vLLM, LM Studio, llama.cpp server, LocalAI, TGI's OpenAI route, etc.
    `endpoint` should already include the /v1 suffix."""

    name = "openai"

    def build_payload(self, model, messages, temperature, max_tokens):
        return {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

    def _chat_url(self):
        return self.endpoint + "/chat/completions"

    def _extract(self, body):
        msg = body["choices"][0]["message"]
        # reasoning models may leave content empty and put the
        # text in reasoning_content; fall back so it isn't mislabelled EMPTY
        content = msg.get("content") or ""
        if not content.strip() and msg.get("reasoning_content"):
            content = msg["reasoning_content"]
            self.last_fallback = True
        return content

    def list_models(self):
        body = _get_json(self.endpoint + "/models", self.timeout,
                         self._auth_headers(), self.ctx)
        return [m.get("id", "") for m in body.get("data", [])]


class ApiStopped(SystemExit):
    """Ends the run at once. Not an Exception, so the per-row error handlers
    in the harness cannot swallow it and keep sending paid requests."""


class FrontierProvider(OpenAIProvider):
    """Hosted API whose identity is kept private.

    The real model ID comes from FRONTIER_MODEL and is sent only when the
    caller passes the alias 'frontier-a'. Replies and errors are scrubbed of
    the key, the address, the model ID, its family name and any extra words in
    FRONTIER_REDACT (comma separated) before anything else sees them."""

    name = "frontier"
    ALIAS = "frontier-a"
    MASK = "[Frontier-A]"
    RETRY_WAITS = (5, 20)         # seconds, for rate limits and server errors
    MAX_FAILURES = 5              # consecutive failures before the run stops

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.model_id = (os.environ.get("FRONTIER_MODEL") or "").strip()
        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0}
        self.failures = 0

    @property
    def display_endpoint(self):
        return "(hidden)"

    def scrub(self, text):
        text = "%s" % text
        host = re.sub(r"^https?://", "", self.endpoint).split("/")[0]
        words = [w.strip() for w in
                 (os.environ.get("FRONTIER_REDACT") or "").split(",")]
        family = re.match(r"[A-Za-z]{2,}", self.model_id.split("/")[-1])
        exact = [self.api_key, self.endpoint, host, self.model_id]
        for x in sorted((x for x in exact if x), key=len, reverse=True):
            text = re.sub(re.escape(x), self.MASK, text, flags=re.IGNORECASE)
        for w in words + ([family.group(0)] if family else []):
            if w:
                text = re.sub(r"(?<![A-Za-z])%s(?![a-z])" % re.escape(w),
                              self.MASK, text, flags=re.IGNORECASE)
        return text

    def _http_problem(self, e):
        """'HTTP 400 code 1234': the status and the API's own error code only."""
        try:
            err = json.loads(e.read().decode("utf-8")).get("error") or {}
            code = err.get("code") if isinstance(err, dict) else None
        except Exception:  # noqa: BLE001 - the body is optional detail
            code = None
        return "HTTP %d%s" % (e.code, " code %s" % code if code else "")

    def chat(self, model, messages, temperature=0.0, max_tokens=250, timeout=None):
        self.last_fallback = False
        if model == self.ALIAS:
            if not self.model_id:
                raise ApiStopped("stopped: FRONTIER_MODEL is not set")
            model = self.model_id
        payload = self.build_payload(model, messages, temperature, max_tokens)
        for wait in (*self.RETRY_WAITS, None):
            status = None
            try:
                body = _post_json(self._chat_url(), payload,
                                  timeout or self.timeout,
                                  self._auth_headers(), self.ctx)
                break
            except urllib.error.HTTPError as e:
                status, problem = e.code, self._http_problem(e)
            except Exception as e:  # noqa: BLE001 - re-raised without details
                problem = type(e).__name__
            problem = self.scrub(problem)
            if status in (401, 403, 404):
                raise ApiStopped("stopped: %s (key, access or model ID "
                                 "rejected)" % problem)
            if wait is None or (status and status != 429 and status < 500):
                # a 400 can be a per-prompt content filter, so it never counts
                # towards stopping the run
                self.failures += status != 400
                if self.failures >= self.MAX_FAILURES:
                    raise ApiStopped("stopped: %d failures in a row, last: %s"
                                     % (self.failures, problem))
                raise RuntimeError(problem)
            time.sleep(wait)
        self.failures = 0
        served = (body.get("model") or "").strip()
        if served and served.lower() != model.lower():
            raise ApiStopped("stopped: the API answered with a different model "
                             "than the one requested")
        u = body.get("usage") or {}
        self.usage["requests"] += 1
        self.usage["input_tokens"] += u.get("prompt_tokens") or 0
        self.usage["output_tokens"] += u.get("completion_tokens") or 0
        return self.scrub(self._extract(body))


class OllamaProvider(Provider):
    """Ollama native API. `endpoint` is the base host, e.g.
    http://gpu-box:11434 (the /api path is added here)."""

    name = "ollama"
    num_ctx = None   # context window in tokens; None = the server's default

    def build_payload(self, model, messages, temperature, max_tokens):
        options = {"temperature": temperature, "num_predict": max_tokens}
        if self.num_ctx:
            options["num_ctx"] = self.num_ctx
        return {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,   # thinking-capable models (Qwen3) else return empty content
            "options": options,
        }

    def _chat_url(self):
        return self.endpoint + "/api/chat"

    def _extract(self, body):
        # non-streaming chat returns {"message": {"role","content","thinking"?}, ...}
        msg = body.get("message", {})
        content = (msg.get("content") or "").strip()
        if not content and msg.get("thinking"):  # fall back to thinking if content empty
            content = msg["thinking"]
            self.last_fallback = True
        return content

    def list_models(self):
        body = _get_json(self.endpoint + "/api/tags", self.timeout,
                         self._auth_headers(), self.ctx)
        return [m.get("name", "") for m in body.get("models", [])]


_REGISTRY = {
    "openai": OpenAIProvider,
    "vllm": OpenAIProvider,       # aliases for the same wire format
    "lmstudio": OpenAIProvider,
    "llamacpp": OpenAIProvider,
    "localai": OpenAIProvider,
    "tgi": OpenAIProvider,
    "frontier": FrontierProvider, # hosted OpenAI-compatible API (endpoint required)
    "ollama": OllamaProvider,
}

# sensible default base URLs when --endpoint is omitted
DEFAULT_ENDPOINTS = {
    "openai": "http://localhost:8085/v1",
    "ollama": "http://localhost:11434",
}

# which env var holds the key, per provider name
_KEY_ENV = {
    "openai": ["OPENAI_API_KEY"],
    "vllm": ["OPENAI_API_KEY"],
    "lmstudio": ["OPENAI_API_KEY"],
    "llamacpp": ["OPENAI_API_KEY"],
    "localai": ["OPENAI_API_KEY"],
    "tgi": ["OPENAI_API_KEY"],
    "frontier": ["FRONTIER_API_KEY"],
    "ollama": ["OLLAMA_API_KEY"],
}


def get_provider(name, endpoint=None, api_key=None, timeout=120, insecure=False):
    name = (name or "openai").lower()
    cls = _REGISTRY.get(name)
    if cls is None:
        raise ValueError("unknown provider %r (choices: %s)"
                         % (name, ", ".join(sorted(_REGISTRY))))
    if not endpoint and name == "frontier":
        endpoint = os.environ.get("FRONTIER_ENDPOINT")
        if not endpoint:
            raise ValueError("provider 'frontier' has no default endpoint: "
                             "set FRONTIER_ENDPOINT")
    if name == "frontier" and api_key is not None:
        raise ValueError("the frontier key is read only from FRONTIER_API_KEY; "
                         "never pass it as an argument")
    if not endpoint:
        endpoint = DEFAULT_ENDPOINTS.get(name, DEFAULT_ENDPOINTS["openai"])
    if api_key is None:
        for var in _KEY_ENV.get(name, []):
            if os.environ.get(var):
                api_key = os.environ[var]
                break
    return cls(endpoint, api_key=api_key, timeout=timeout, insecure=insecure)


if __name__ == "__main__":
    # quick connectivity probe:  python providers.py <provider> [endpoint]
    import sys
    prov = sys.argv[1] if len(sys.argv) > 1 else "openai"
    ep = sys.argv[2] if len(sys.argv) > 2 else None
    p = get_provider(prov, ep)
    print("provider:", p.name, "endpoint:", p.display_endpoint)
    if prov == "frontier":
        print("reachable:", p.health())      # model names stay private
    elif p.health():
        print("reachable. models:", ", ".join(p.list_models()) or "(none listed)")
    else:
        print("NOT reachable at", p.display_endpoint)
