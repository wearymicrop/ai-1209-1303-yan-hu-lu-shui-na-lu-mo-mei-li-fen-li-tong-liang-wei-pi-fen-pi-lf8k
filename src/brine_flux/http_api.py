"""Stdlib ThreadingHTTPServer API using declarative BrineRouter specs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Tuple

from brine_flux.pipeline import BrineFluxCoordinator
from brine_flux.pond_state import PolicyRevNotFoundError, PondRevisionConflictError


EndpointCallable = Callable[[Dict[str, Any]], Dict[str, Any]]


@dataclass(frozen=True)
class EndpointSpec:
    http_method: str
    url_path: str
    summary: str
    callback: EndpointCallable


class BrineRouter:
    """Declarative router dispatching brine_flux HTTP requests in-process or over TCP."""

    def __init__(self, engine: BrineFluxCoordinator) -> None:
        self._engine = engine
        self._specs: List[EndpointSpec] = [
            EndpointSpec("GET", "/healthz", "Service liveness and policy revision", self._healthz),
            EndpointSpec("GET", "/routes", "Registered HTTP endpoint catalog", self._routes),
            EndpointSpec("GET", "/brine/v1/state", "Current checkpoint, quarantine, and audit state", self._state),
            EndpointSpec("POST", "/brine/v1/aggregate", "Aggregate readings and commit checkpoint", self._aggregate),
            EndpointSpec("POST", "/brine/v1/verify", "Run 5-way permutation parity and balance check", self._verify),
            EndpointSpec("POST", "/brine/v1/retract", "Install membrane policy or retract committed cycle", self._retract_or_policy),
        ]

    @property
    def engine(self) -> BrineFluxCoordinator:
        return self._engine

    def dispatch(self, method: str, path: str, body_bytes: bytes = b"") -> Tuple[int, Dict[str, Any]]:
        clean_url = path.split("?", 1)[0]
        target_method = method.upper()
        matched = next(
            (sp for sp in self._specs if sp.http_method == target_method and sp.url_path == clean_url),
            None,
        )
        if matched is None:
            return 404, {"err": "unknown_route", "method": target_method, "url": clean_url}

        payload: Dict[str, Any] = {}
        if body_bytes:
            try:
                loaded = json.loads(body_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return 400, {"err": "invalid_json_body", "detail": str(exc)}
            if not isinstance(loaded, dict):
                return 400, {"err": "expected_json_object"}
            payload = loaded

        try:
            return 200, matched.callback(payload)
        except PondRevisionConflictError as exc:
            return 409, {"err": "rev_seq_conflict", "detail": str(exc)}
        except PolicyRevNotFoundError as exc:
            return 404, {"err": "policy_rev_missing", "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return 400, {"err": "validation_failed", "detail": str(exc)}

    def _healthz(self, _body: Dict[str, Any]) -> Dict[str, Any]:
        pol = self._engine.state_db.active_policy()
        return {
            "ok": True,
            "component": "brine_flux",
            "policy_rev": pol.policy_rev,
            "rev_seq": self._engine.current_rev_seq(),
        }

    def _routes(self, _body: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "catalog": [
                {"method": sp.http_method, "path": sp.url_path, "summary": sp.summary}
                for sp in self._specs
            ]
        }

    def _state(self, _body: Dict[str, Any]) -> Dict[str, Any]:
        return self._engine.state_report()

    def _aggregate(self, body: Dict[str, Any]) -> Dict[str, Any]:
        readings = body["readings"]
        if not isinstance(readings, list):
            raise ValueError("readings field must be a JSON array")
        return self._engine.aggregate_cycle(
            cycle_id=str(body["cycle_id"]),
            readings=readings,
            start_epoch=body.get("start_epoch"),
            end_epoch=body.get("end_epoch"),
            chunk_size=int(body.get("chunk_size", 4)),
            pad_tail_chunk=bool(body.get("pad_tail_chunk", False)),
            expected_rev_seq=body.get("expected_rev_seq"),
            policy_rev=body.get("policy_rev"),
        )

    def _verify(self, body: Dict[str, Any]) -> Dict[str, Any]:
        readings = body["readings"]
        if not isinstance(readings, list):
            raise ValueError("readings field must be a JSON array")
        return self._engine.verify_cycle(
            cycle_id=str(body.get("cycle_id", "verify-probe")),
            readings=readings,
            start_epoch=body.get("start_epoch"),
            end_epoch=body.get("end_epoch"),
            chunk_size=int(body.get("chunk_size", 4)),
            pad_tail_chunk=bool(body.get("pad_tail_chunk", False)),
            policy_rev=body.get("policy_rev"),
        )

    def _retract_or_policy(self, body: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(body.get("mode", "retract"))
        if mode == "install_policy":
            return self._engine.install_policy(body, enable=bool(body.get("enable", True)))
        return self._engine.retract_cycle(
            cycle_id=str(body["cycle_id"]),
            cause=str(body.get("cause", "http_retract")),
        )


def start_brine_http_server(
    host: str,
    port: int,
    engine: BrineFluxCoordinator,
) -> ThreadingHTTPServer:
    router = BrineRouter(engine)

    class BrineHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self._respond("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._respond("POST")

        def _respond(self, method: str) -> None:
            clen = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(clen) if clen > 0 else b""
            code, obj = router.dispatch(method, self.path, body)
            blob = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

    return ThreadingHTTPServer((host, port), BrineHandler)
