"""Muse Glimmer's assistant-recipient messages, ATEM calls and effort controls."""

import json
from dataclasses import replace

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from dev.tests import server_fixtures as fixtures
from server import constraints, output, protocol, tool_schema
from server.chat_format import MUSE_GLIMMER
from server.chat_templates import ChatTemplates

# A small template with the checkpoint's effort vocabulary and generation
# prefix. The fixture can run without either of the 30B checkpoints.
TEMPLATE = """
{%- set levels = {'low':8,'medium':32,'high':256,'xhigh':512} -%}
{%- set level = reasoning_effort | default('xhigh') -%}
{%- if level not in levels -%}{{ raise_exception('bad effort') }}{%- endif -%}
{{- 'Reasoning strength: ' ~ levels[level] ~ '.' -}}
{%- if response_format -%}{{- response_format.json_schema.schema | tojson -}}{%- endif -%}
{%- for m in messages -%}
{{- '<|start|>' ~ m.role -}}
{%- if m.recipient -%}{{- ' to=' ~ m.recipient -}}{%- endif -%}
{%- if m.role == 'tool' -%}{{- ' ' ~ m.name -}}{%- endif -%}
{{- '<|message|>' ~ (m.content | string | replace('<|', '< |')) ~ '<|eot|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}
"""
NEXT = "<|eom|><|start|>assistant"
THINK = " to=self<|message|>Inspect." + NEXT
UPDATE = " to=commentary<|message|>Checking." + NEXT
ANSWER = " to=user<|message|>Sunny."
CALL = (
    ' to=weather<|message|><atem:function_calls>\n<atem:invoke name="weather">\n'
    '<atem:parameter name="city"> Paris </atem:parameter>\n'
    '<atem:parameter name="days">3</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city", "days"],
                "additionalProperties": False,
            },
        },
    }
]


class MuseChatTests(fixtures.HarnessTestCase):
    @classmethod
    def setUpClass(cls):
        backend = Tokenizer(models.BPE())
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        backend.train_from_iterator(
            [THINK, UPDATE, ANSWER, CALL],
            trainers.BpeTrainer(
                vocab_size=350,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                show_progress=False,
            ),
        )
        backend.add_special_tokens(
            [
                AddedToken(t, normalized=False)
                for t in MUSE_GLIMMER.stop_tokens + MUSE_GLIMMER.visible_tags
            ]
        )
        cls.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, eos_token=MUSE_GLIMMER.stop_tokens[0]
        )
        cls.tokenizer.chat_template = TEMPLATE
        cls.templates = ChatTemplates(cls.tokenizer)
        ids = cls.tokenizer.convert_tokens_to_ids
        cls.format = replace(
            MUSE_GLIMMER,
            think_end_id=ids(MUSE_GLIMMER.think_close),
            think_start_ids=tuple(
                cls.tokenizer.encode(MUSE_GLIMMER.think_open, add_special_tokens=False)
            ),
            call_open_id=ids(MUSE_GLIMMER.call_syntax.call_tag),
        )
        constraints.validate_tokenizer(cls.tokenizer, cls.format)
        ready = protocol.ReadyEvent(
            4,
            4096,
            False,
            len(cls.tokenizer),
            9,
            tuple(map(ids, cls.format.stop_tokens)),
        )
        cls.factory = constraints.ConstraintFactory(
            constraints.ConstraintFactory.table(
                cls.tokenizer, cls.format, len(cls.tokenizer)
            ),
            ready,
        )

    def serve(self, *outputs):
        plans = [
            fixtures.Plan(
                [[t] for t in self.tokenizer.encode(text, add_special_tokens=False)]
            )
            for text in outputs
        ]
        return self.harness(
            fixtures.FakeRuntime(*plans),
            tokenizer=self.tokenizer,
            vision=False,
            max_context=4096,
            chat_format=self.format,
            chat_templates=self.templates,
            constraint_factory=self.factory,
        )

    def test_template_options_and_history(self):
        app = self.serve().app
        self.assertEqual(
            app.reasoning,
            {
                "thinks": True,
                "efforts": ["low", "medium", "high", "xhigh"],
                "default": "xhigh",
            },
        )
        for options, level in [
            ({}, 512),
            ({"reasoning_effort": "low"}, 8),
            ({"reasoning_effort": "medium"}, 32),
            ({"reasoning_effort": "high"}, 256),
            ({"reasoning_effort": "xhigh"}, 512),
            ({"reasoning_strength": "high"}, 256),
            ({"chat_template_kwargs": {"reasoning_strength": "medium"}}, 32),
            ({"reasoning_effort": "none"}, 8),
            ({"enable_thinking": False}, 8),
        ]:
            with self.subTest(options=options):
                prompt = app.apply_template(
                    fixtures.chat_body(**options), deadline=fixtures.FOREVER
                )
                self.assertIn(f"Reasoning strength: {level}.", prompt)
                self.assertTrue(prompt.endswith("<|start|>assistant"))
        messages = [
            {"role": "user", "content": "Quote <|eom|>."},
            {"role": "assistant", "recipient": "commentary", "content": "Checking."},
            {"role": "tool", "name": "weather", "content": "Sunny."},
        ]
        rendered = app.apply_template(
            fixtures.chat_body(messages=messages), deadline=fixtures.FOREVER
        )
        self.assertIn("Quote < |eom|>.", rendered)
        self.assertIn("assistant to=commentary<|message|>Checking.", rendered)
        self.assertIn("tool weather<|message|>Sunny.", rendered)

    def test_recipient_headers_can_be_split_anywhere(self):
        text = THINK + UPDATE + THINK + ANSWER
        for size in range(1, len(text) + 1):
            splitter = output.ReasoningSplitter(False, False, self.format)
            parts = [
                part
                for i in range(0, len(text), size)
                for part in splitter.put(text[i : i + size])
            ] + splitter.finish()
            self.assertEqual(
                "".join(v for k, v in parts if k == "reasoning_content"),
                "Inspect.Inspect.",
            )
            self.assertEqual(
                "".join(v for k, v in parts if k == "content"), "Checking.\n\nSunny."
            )
            self.assertFalse(splitter.reasoning)
        splitter = output.ReasoningSplitter(False, True, self.format)
        self.assertEqual(splitter.put(" to=se") + splitter.finish(), [])
        splitter = output.ReasoningSplitter(False, True, self.format)
        self.assertEqual(
            splitter.put(" to=weather<|message|>Oops"), [("content", "Oops")]
        )

    def test_structured_reply_and_budget(self):
        reply = THINK + ' to=user<|message|>{"ok":true}'
        server = self.serve(reply)
        body = fixtures.chat_body(
            response_format={"type": "json_object"},
            max_tokens=128,
            thinking_token_budget=16,
        )
        prompt = server.app.apply_template(body, deadline=fixtures.FOREVER)
        self.assertIn('"type": "object"', prompt)
        status, _, data = server.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, data)
        message = json.loads(data)["choices"][0]["message"]
        self.assertEqual(json.loads(message["content"]), {"ok": True})
        frame = server.backend.runtime.requests[0].frame
        self.assertTrue(frame.flags & protocol.RequestFlag.THINKING_RETURNS)
        self.assertEqual(frame.thinking_budget.start, self.format.think_start_ids)

    def test_chat_tools_and_streaming(self):
        reply = THINK + UPDATE + CALL + NEXT + CALL
        server = self.serve(reply, reply)
        body = fixtures.chat_body(tools=TOOLS, tool_choice="required")
        status, _, data = server.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, data)
        response = json.loads(data)
        choice = response["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        message = choice["message"]
        self.assertEqual(message["content"], "Checking.")
        self.assertEqual(message["reasoning_content"], "Inspect.")
        self.assertEqual(
            response["usage"]["completion_tokens_details"]["reasoning_tokens"],
            len(self.tokenizer.encode("Inspect.", add_special_tokens=False)),
        )
        self.assertEqual(len(message["tool_calls"]), 2)
        for call in message["tool_calls"]:
            self.assertEqual(call["function"]["name"], "weather")
            self.assertEqual(
                json.loads(call["function"]["arguments"]),
                {"city": " Paris ", "days": 3},
            )
        status, _, data = server.request(
            "POST", "/v1/chat/completions", body | {"stream": True}
        )
        self.assertEqual(status, 200, data)
        deltas = [
            event["choices"][0]["delta"]
            for event in fixtures.stream_events(data)
            if event.get("choices")
        ]
        self.assertEqual("".join(d.get("content") or "" for d in deltas), "Checking.")
        for i in range(2):
            args = "".join(
                c["function"].get("arguments", "")
                for d in deltas
                for c in d.get("tool_calls") or ()
                if c["index"] == i
            )
            self.assertEqual(json.loads(args), {"city": " Paris ", "days": 3})

    def test_atem_example_in_user_text_is_not_a_call(self):
        example = CALL.split("<|message|>", 1)[1]
        text = " to=user<|message|>" + example
        server = self.serve(text)
        status, _, data = server.request(
            "POST", "/v1/chat/completions", fixtures.chat_body(tools=TOOLS)
        )
        self.assertEqual(status, 200, data)
        message = json.loads(data)["choices"][0]["message"]
        self.assertEqual(message["content"], example)
        self.assertFalse(message.get("tool_calls"))

    def test_unconstrained_tool_recipient_must_match_the_invocation(self):
        tools = [
            {"type": "function", "function": {"name": name}}
            for name in ("weather", "other")
        ]
        mismatch = CALL.replace("to=weather", "to=other")
        generic = CALL.replace("to=weather", "to=tool")
        server = self.serve(mismatch, mismatch, generic)
        body = fixtures.chat_body(tools=tools)
        status, _, data = server.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, data)
        message = json.loads(data)["choices"][0]["message"]
        self.assertFalse(message.get("tool_calls"))
        self.assertEqual(message["content"], mismatch.split("<|message|>", 1)[1])
        status, _, data = server.request(
            "POST", "/v1/chat/completions", body | {"stream": True}
        )
        self.assertEqual(status, 200, data)
        for event in fixtures.stream_events(data):
            for choice in event.get("choices", ()):
                self.assertFalse(choice["delta"].get("tool_calls"))
        status, _, data = server.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, data)
        calls = json.loads(data)["choices"][0]["message"]["tool_calls"]
        self.assertEqual([call["function"]["name"] for call in calls], ["weather"])

    def test_tool_names_cannot_shadow_message_recipients(self):
        server = self.serve()
        for name in ("self", "user", "commentary"):
            with self.subTest(name=name):
                tool = {"type": "function", "function": {"name": name}}
                status, _, data = server.request(
                    "POST",
                    "/v1/chat/completions",
                    fixtures.chat_body(tools=[tool], tool_choice="required"),
                )
                self.assertEqual(status, 400, data)
                self.assertIn("message recipient", json.loads(data)["error"]["message"])

    def test_grammar_follows_the_recipient(self):
        policy = tool_schema.normalize_tools(TOOLS, "required", True)[1]
        tools = tool_schema.tool_grammar(policy, False, chat_format=self.format)
        schema = tool_schema.json_grammar(
            {"type": "object"}, False, chat_format=self.format
        )
        for grammar, text, expected in (
            (tools, CALL, True),
            (tools, THINK + UPDATE + CALL + NEXT + CALL, True),
            (tools, UPDATE + THINK + CALL, True),
            (tools, ANSWER, False),
            (tools, CALL.replace(">3<", ">false<"), False),
            (tools, CALL.replace("to=weather", "to=other"), False),
            (schema, THINK + ' to=user<|message|>{"ok":true}', True),
            (schema, '{"ok":true}', False),
        ):
            with self.subTest(text=text):
                matcher = self.factory.create(grammar).matcher
                tokens = self.tokenizer.encode(text, add_special_tokens=False)
                self.assertEqual(
                    matcher.consume_tokens(tokens) and matcher.is_accepting(), expected
                )
