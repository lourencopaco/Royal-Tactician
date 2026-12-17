import io
import unittest

from llama_index.core.base.llms.types import ImageBlock, MessageRole, TextBlock
from llama_index.llms.google_genai.utils import prepare_chat_params

from royal_tactician.chat import (
    DEFAULT_IMAGE_PROMPT,
    build_chat_history,
    extract_uploaded_images,
    infer_image_mimetype,
)


class _DummyUpload:
    def __init__(self, data: bytes, name: str, file_type: str | None = None):
        self._data = data
        self.name = name
        self.type = file_type

    def getvalue(self) -> bytes:
        return self._data


class TestMultimodalChat(unittest.TestCase):
    def test_infer_image_mimetype(self):
        self.assertEqual(infer_image_mimetype("shot.jpg", "image/jpeg"), "image/jpeg")
        self.assertEqual(infer_image_mimetype("shot.webp", None), "image/webp")
        self.assertEqual(infer_image_mimetype("shot.unknown", "application/octet-stream"), "image/png")

    def test_extract_uploaded_images_skips_empty_files(self):
        files = [
            _DummyUpload(b"png-bytes", "match.png", "image/png"),
            _DummyUpload(b"", "empty.png", "image/png"),
            io.BytesIO(b"jpeg-bytes"),
        ]
        extracted = extract_uploaded_images(files)
        self.assertEqual(len(extracted), 2)
        self.assertEqual(extracted[0]["name"], "match.png")
        self.assertEqual(extracted[0]["mime_type"], "image/png")
        self.assertEqual(extracted[0]["data"], b"png-bytes")
        self.assertEqual(extracted[1]["name"], "imagem.png")
        self.assertEqual(extracted[1]["data"], b"jpeg-bytes")

    def test_build_chat_history_with_images_and_default_prompt(self):
        messages = [
            {"role": "assistant", "content": "Olá!"},
            {
                "role": "user",
                "content": "",
                "images": [
                    {
                        "data": b"fake-image-bytes",
                        "mime_type": "image/jpeg",
                        "name": "arena.jpg",
                    }
                ],
            },
            {"role": "assistant", "content": "Deves defender com Knight."},
            {"role": "user", "content": "E se tiver pouco elixir?"},
        ]

        history = build_chat_history(
            messages,
            player_context="Jogador: skehmet",
            battle_log_context="Resumo recente (1 partidas): 1 vitórias",
        )

        # Initial assistant greeting is skipped; SYSTEM + 3 turns remain.
        self.assertEqual(len(history), 4)
        self.assertEqual(history[0].role, MessageRole.SYSTEM)
        self.assertIn("Jogador: skehmet", history[0].content)
        self.assertIn("Resumo recente", history[0].content)

        first_user = history[1]
        self.assertEqual(first_user.role, MessageRole.USER)
        self.assertIsInstance(first_user.blocks[0], TextBlock)
        self.assertEqual(first_user.blocks[0].text, DEFAULT_IMAGE_PROMPT)
        self.assertIsInstance(first_user.blocks[1], ImageBlock)
        self.assertEqual(first_user.blocks[1].image_mimetype, "image/jpeg")

        # Verify conversion to Google GenAI payload works end-to-end
        next_msg, chat_kwargs = prepare_chat_params("gemini-3.5-flash", list(history))
        self.assertEqual(len(chat_kwargs["history"]), 2)
        self.assertEqual(len(next_msg.parts), 1)
        self.assertEqual(
            chat_kwargs["history"][0].parts[1].inline_data.mime_type,
            "image/jpeg",
        )


if __name__ == "__main__":
    unittest.main()
