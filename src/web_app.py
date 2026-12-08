"""Local-network HTML Workbench HTTP endpoints."""

import json
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from experiment_controller import ExperimentController
from models import ConversationComparison, SearchMetadata


MAX_REQUEST_BYTES = 1_000_000
HISTORY_DISPLAY_LIMIT = 10
WEB_ROOT = Path(__file__).resolve().parent / "web"


class WebWorkbenchHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, controller: ExperimentController, **kwargs):
        self.controller = controller
        super().__init__(*args, **kwargs)

    def log_message(self, format_string: str, *args) -> None:
        print(f"WebWorkbench {self.client_address[0]} - {format_string % args}")

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    @staticmethod
    def _search_json(search: SearchMetadata | None) -> dict[str, object] | None:
        if search is None:
            return None
        return {
            "status": search.status,
            "query": search.query,
            "result_count": search.result_count,
            "elapsed_ms": search.elapsed_ms,
            "source_urls": list(search.source_urls),
        }

    @staticmethod
    def _comparison_json(comparison: ConversationComparison) -> dict[str, object]:
        return {
            "comparison_id": comparison.comparison_id,
            "conversation_id": comparison.conversation_id,
            "stimulus": comparison.stimulus.content,
            "status": comparison.status,
            "started_at": comparison.started_at,
            "completed_at": comparison.completed_at,
            "history_turn_ids": list(comparison.history_turn_ids),
            "context_truncated_turns": comparison.context_truncated_turns,
            "results": [
                {
                    "ai_mode_id": result.ai_mode_id,
                    "prompt_id": result.prompt_id,
                    "status": result.status,
                    "response": result.response_text,
                    "agent_id": result.agent_id,
                    "failed_stage": result.failed_stage,
                    "error_info": result.error_info,
                    "completed_at": result.completed_at,
                    "search": WebWorkbenchHandler._search_json(result.search),
                }
                for result in comparison.results
            ],
        }

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if path == "/api/conversation-evaluation-logs":
            try:
                body = self.controller.evaluation_logger.read_all()
            except FileNotFoundError:
                self._send_error(404, "Evaluation logs not found")
                return
            except OSError:
                self._send_error(500, "Evaluation log download failed")
                return
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "application/x-ndjson; charset=utf-8",
            )
            self.send_header(
                "Content-Disposition",
                'attachment; filename="conversation-evaluation-logs.jsonl"',
            )
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/":
            body = (WEB_ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/conversations":
            conversations = self.controller.conversation_manager.list_conversations()
            items = []
            for conversation in conversations:
                turns = self.controller.conversation_manager.get_turns(
                    conversation.conversation_id, limit=1
                )
                preview = turns[0].stimulus.content if turns else "会話"
                items.append(
                    {
                        "conversation_id": conversation.conversation_id,
                        "title": conversation.title,
                        "updated_at": conversation.updated_at,
                        "label": f"{preview[:48]} · {conversation.updated_at}",
                    }
                )
            self._send_json(200, {"conversations": items})
            return
        prefix = "/api/conversations/"
        suffix = "/turns"
        if path.startswith(prefix) and path.endswith(suffix):
            conversation_id = unquote(path[len(prefix):-len(suffix)])
            try:
                self.controller.conversation_manager.get_conversation(conversation_id)
                turns = self.controller.conversation_manager.get_turns(
                    conversation_id,
                    limit=HISTORY_DISPLAY_LIMIT,
                    newest_first=True,
                )
            except LookupError as exc:
                self._send_error(404, str(exc))
                return
            self._send_json(
                200,
                {
                    "turns": [
                        {
                            "turn_id": turn.turn_id,
                            "turn_number": turn.turn_number,
                            "ai_mode_id": turn.ai_mode_id,
                            "prompt_id": turn.prompt_id,
                            "purpose_id": turn.purpose_id,
                            "stimulus": turn.stimulus.content,
                            "status": turn.status,
                            "response": turn.response_text,
                            "failed_stage": turn.failed_stage,
                            "error_info": turn.error_info,
                            "context_truncated_turns": turn.context_truncated_turns,
                            "search": None,
                        }
                        for turn in turns
                    ]
                },
            )
            return
        comparison_suffix = "/comparisons"
        if path.startswith(prefix) and path.endswith(comparison_suffix):
            conversation_id = unquote(path[len(prefix):-len(comparison_suffix)])
            try:
                self.controller.conversation_manager.get_conversation(conversation_id)
                comparisons = self.controller.conversation_manager.get_comparisons(
                    conversation_id,
                    limit=HISTORY_DISPLAY_LIMIT,
                )
            except LookupError as exc:
                self._send_error(404, str(exc))
                return
            self._send_json(
                200,
                {"comparisons": [self._comparison_json(item) for item in comparisons]},
            )
            return
        self._send_error(404, "Not found")

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path not in {"/api/turn", "/api/compare"}:
            self._send_error(404, "Not found")
            return
        if self.headers.get_content_type() != "application/json":
            self._send_error(415, "Content-Type must be application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_error(400, "A valid Content-Length header is required")
            return
        if length < 1 or length > MAX_REQUEST_BYTES:
            self._send_error(413, f"Request body must be between 1 and {MAX_REQUEST_BYTES} bytes")
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            self._send_error(400, f"Invalid UTF-8 JSON request: {exc}")
            return
        if not isinstance(payload, dict):
            self._send_error(400, "Request body must be a JSON object")
            return
        content = payload.get("content")
        ai_mode_id = payload.get("ai_mode_id")
        conversation_id = payload.get("conversation_id")
        evaluation_enabled = payload.get("evaluation_enabled", False)
        if not isinstance(content, str):
            self._send_error(400, "content must be a string")
            return
        if path == "/api/turn" and not isinstance(ai_mode_id, str):
            self._send_error(400, "ai_mode_id must be a string")
            return
        if path == "/api/turn" and not isinstance(evaluation_enabled, bool):
            self._send_error(400, "evaluation_enabled must be a boolean")
            return
        if conversation_id is not None and not isinstance(conversation_id, str):
            self._send_error(400, "conversation_id must be a string or null")
            return
        if path == "/api/compare":
            try:
                comparison = self.controller.run_mode_comparison(
                    content,
                    conversation_id,
                )
            except ValueError as exc:
                self._send_error(400, str(exc))
                return
            except LookupError as exc:
                self._send_error(404, str(exc))
                return
            except RuntimeError as exc:
                self._send_error(409, str(exc))
                return
            payload = self._comparison_json(comparison)
            payload["success"] = comparison.status == "completed"
            self._send_json(200, payload)
            return
        try:
            result = self.controller.run_conversation_turn(
                content,
                ai_mode_id,
                conversation_id,
                evaluation_enabled,
            )
        except ValueError as exc:
            self._send_error(400, str(exc))
            return
        except LookupError as exc:
            self._send_error(404, str(exc))
            return
        except RuntimeError as exc:
            self._send_error(409, str(exc))
            return
        self._send_json(
            200 if result.success else 422,
            {
                "success": result.success,
                "conversation_id": result.conversation_id,
                "turn_id": result.turn_id,
                "purpose_ids": list(result.purpose_ids),
                "response": result.agent_response.text if result.agent_response else None,
                "failed_stage": result.failed_stage,
                "error_info": result.error_info,
                "context_truncated_turns": result.context_truncated_turns,
                "search": (
                    self._search_json(result.agent_response.search)
                    if result.agent_response
                    else None
                ),
            },
        )


def create_web_server(
    controller: ExperimentController,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    handler = partial(WebWorkbenchHandler, controller=controller)
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server
