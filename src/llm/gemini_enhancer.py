"""On-demand gemini-3.8-flash text enhancer with macOS Keychain & local audit ledger.

Privacy & Security:
  - Default OFF (`llm.enabled = false` and all task switches `false`).
  - Only sends the single current sentence (<= 200 chars), never history or clipboard.
  - Credentials stored strictly in macOS Keychain (`io.github.neuralime.gemini`).
  - Outbound host strictly checked against `privacy.outbound_whitelist`.
  - Every attempted external call is logged locally in `llm_audit.jsonl` (0600)
    and summarized in `llm_usage_report.txt` (0600).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

KEYCHAIN_SERVICE = "io.github.neuralime.gemini"
APP_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "NeuralIME"
AUDIT_LOG_PATH = APP_SUPPORT_DIR / "llm_audit.jsonl"
USAGE_REPORT_PATH = APP_SUPPORT_DIR / "llm_usage_report.txt"

SYSTEM_PROMPTS = {
    "fix": "你是中文输入法整句纠错助手。修正输入句子中的同音错别字、常见笔误或明显语序问题，保持原意与语气不变。只输出修正后的最终文本本身，不要任何解释、引号或前缀。",
    "polish": "你是文字润色助手。在完全保留原意的前提下，让这句话更自然、精炼、得体。只输出润色后的最终文本本身，不要任何解释或引号。",
    "translate": "你是中英互译助手。若输入以中文为主则译为自然地道的英文；若输入以英文为主则译为自然流畅的中文。只输出译文文本本身，不要任何解释或引号。",
}

_GCLOUD_TOKEN_CACHE: tuple[str, float] | None = None


def set_keychain_secret(account: str, value: str) -> None:
    subprocess.run(
        [
            "/usr/bin/security",
            "add-generic-password",
            "-U",
            "-s",
            KEYCHAIN_SERVICE,
            "-a",
            account,
            "-w",
            value,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def get_keychain_secret(account: str) -> str | None:
    res = subprocess.run(
        [
            "/usr/bin/security",
            "find-generic-password",
            "-s",
            KEYCHAIN_SERVICE,
            "-a",
            account,
            "-w",
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return None
    val = res.stdout.strip()
    return val if val else None


def _get_gcloud_access_token() -> str | None:
    global _GCLOUD_TOKEN_CACHE
    now = time.monotonic()
    if _GCLOUD_TOKEN_CACHE is not None and (now - _GCLOUD_TOKEN_CACHE[1]) < 2400:
        return _GCLOUD_TOKEN_CACHE[0]

    gcloud_bin = shutil.which("gcloud") or "/opt/homebrew/bin/gcloud"
    if not Path(gcloud_bin).exists():
        return None
    try:
        res = subprocess.run(
            [gcloud_bin, "auth", "print-access-token"],
            capture_output=True,
            text=True,
            timeout=12.0,
        )
        if res.returncode == 0:
            tok = res.stdout.strip()
            if tok:
                _GCLOUD_TOKEN_CACHE = (tok, now)
                return tok
    except Exception:
        return None
    return None


def _ensure_secure_dir() -> None:
    APP_SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(APP_SUPPORT_DIR, 0o700)


def _append_audit_and_refresh_report(entry: dict) -> None:
    _ensure_secure_dir()
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    os.chmod(AUDIT_LOG_PATH, 0o600)

    # Refresh human-readable monthly summary + last 20 requests
    cur_month = datetime.now(timezone.utc).strftime("%Y-%m")
    month_calls = 0
    month_in_tok = 0
    month_out_tok = 0
    recent: list[dict] = []
    for line in AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        recent.append(rec)
        if rec.get("month") == cur_month:
            month_calls += 1
            month_in_tok += int(rec.get("input_tokens", 0))
            month_out_tok += int(rec.get("output_tokens", 0))

    est_usd = (month_in_tok * 0.15 + month_out_tok * 0.60) / 1_000_000.0
    lines = [
        f"Neural IME — Gemini 本地发送审计与月度统计 ({cur_month})",
        "=" * 64,
        f"本月调用次数 : {month_calls}",
        f"本月输入 Token: {month_in_tok}",
        f"本月输出 Token: {month_out_tok}",
        f"估算费用 (USD): ${est_usd:.5f}",
        "",
        "最近 20 条外发请求记录（仅存本机）:",
        "-" * 64,
    ]
    for r in recent[-20:][::-1]:
        lines.append(
            f"[{r.get('timestamp')}] mode={r.get('mode')} status={r.get('status')} "
            f"host={r.get('host')} lat={r.get('latency_ms')}ms "
            f"in={r.get('input_tokens', 0)} out={r.get('output_tokens', 0)}"
        )
        lines.append(f"  发送: {r.get('sent_text', '')}")
        if r.get("result_text"):
            lines.append(f"  返回: {r.get('result_text', '')}")
    USAGE_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(USAGE_REPORT_PATH, 0o600)


def read_monthly_stats() -> dict:
    cur_month = datetime.now(timezone.utc).strftime("%Y-%m")
    calls = 0
    in_tok = 0
    out_tok = 0
    recent: list[dict] = []
    if AUDIT_LOG_PATH.exists():
        for line in AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            recent.append(rec)
            if rec.get("month") == cur_month:
                calls += 1
                in_tok += int(rec.get("input_tokens", 0))
                out_tok += int(rec.get("output_tokens", 0))
    return {
        "month": cur_month,
        "calls": calls,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "recent": recent[-10:],
    }


def enhance_text(
    mode: str,
    text: str,
    cfg: dict,
    timeout_ms: int | None = None,
) -> dict:
    """Enhance a single sentence using gemini-3.8-flash; silent fallback on error/timeout."""
    llm_cfg = cfg.get("llm", {})
    if not llm_cfg.get("enabled", False):
        return {"ok": False, "reason": "disabled", "text": text}
    if not llm_cfg.get("tasks", {}).get(mode, False):
        return {"ok": False, "reason": "task_disabled", "text": text}
    if mode not in SYSTEM_PROMPTS:
        return {"ok": False, "reason": "unknown_mode", "text": text}

    clean_text = text.strip()[:200]
    if not clean_text:
        return {"ok": False, "reason": "empty", "text": text}

    whitelist = set(cfg.get("privacy", {}).get("outbound_whitelist", []))
    model_id = str(llm_cfg.get("model", "gemini-3.8-flash"))
    eff_timeout_s = max(0.01, float(timeout_ms if timeout_ms is not None else llm_cfg.get("timeout_ms", 2500)) / 1000.0)

    # Resolve credentials from macOS Keychain (Vertex AI preferred, AI Studio fallback)
    vertex_project = get_keychain_secret("vertex_project")
    api_key = get_keychain_secret("api_key")

    host = ""
    path = ""
    headers = {"Content-Type": "application/json"}

    if vertex_project:
        tok = _get_gcloud_access_token()
        if tok:
            host = "aiplatform.googleapis.com"
            path = f"/v1/projects/{vertex_project}/locations/global/publishers/google/models/{model_id}:generateContent"
            headers["Authorization"] = f"Bearer {tok}"

    if not host and api_key:
        host = "generativelanguage.googleapis.com"
        path = f"/v1beta/models/{model_id}:generateContent?key={api_key}"

    if not host:
        return {"ok": False, "reason": "no_credentials", "text": text}

    if host not in whitelist:
        return {"ok": False, "reason": "host_not_whitelisted", "text": text}

    payload = json.dumps(
        {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPTS[mode]}]},
            "contents": [{"role": "user", "parts": [{"text": clean_text}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 256,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        },
        ensure_ascii=False,
    ).encode("utf-8")

    t0 = time.perf_counter()
    now_dt = datetime.now(timezone.utc)
    status_str = "error"
    out_text = ""
    in_tok = 0
    out_tok = 0

    try:
        cmd = [
            "/usr/bin/curl",
            "-sS",
            "--connect-timeout",
            f"{min(2.5, eff_timeout_s):.2f}",
            "--max-time",
            f"{eff_timeout_s:.2f}",
            "-w",
            "\n%{http_code}",
            "-X",
            "POST",
            "-H",
            "Content-Type: application/json",
        ]
        if eff_timeout_s >= 2.0:
            cmd.extend(["--retry", "2", "--retry-delay", "0", "--retry-all-errors"])
        if "Authorization" in headers:
            cmd.extend(["-H", f"Authorization: {headers['Authorization']}"])
        cmd.extend(["--data-binary", "@-", f"https://{host}{path}"])

        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            timeout=eff_timeout_s + 0.5,
        )
        if proc.returncode == 28:
            status_str = "timeout"
        elif proc.returncode != 0:
            status_str = "network_error"
        else:
            raw_out = proc.stdout.decode("utf-8", errors="replace")
            body_str, _, code_str = raw_out.rpartition("\n")
            http_code = int(code_str.strip()) if code_str.strip().isdigit() else 0
            if http_code == 200:
                data = json.loads(body_str)
                cands = data.get("candidates", [])
                if cands:
                    parts = cands[0].get("content", {}).get("parts", [])
                    if parts:
                        out_text = str(parts[0].get("text", "")).strip()
                usage = data.get("usageMetadata", {})
                in_tok = int(usage.get("promptTokenCount", 0))
                out_tok = int(usage.get("candidatesTokenCount", 0))
                status_str = "ok" if out_text else "empty_response"
            else:
                status_str = f"http_{http_code}"
    except subprocess.TimeoutExpired:
        status_str = "timeout"
    except OSError:
        status_str = "network_error"
    except Exception:
        status_str = "error"

    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _append_audit_and_refresh_report(
        {
            "timestamp": now_dt.isoformat(),
            "month": now_dt.strftime("%Y-%m"),
            "mode": mode,
            "model": model_id,
            "host": host,
            "sent_text": clean_text,
            "result_text": out_text,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "latency_ms": lat_ms,
            "status": status_str,
        }
    )

    if status_str == "ok" and out_text:
        return {
            "ok": True,
            "text": out_text,
            "latency_ms": lat_ms,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }
    return {"ok": False, "reason": status_str, "text": text, "latency_ms": lat_ms}
