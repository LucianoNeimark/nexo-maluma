import json

import pytest

from nexo.product.scan import scan_files


def test_python_annotated_and_wrapper_import():
    files = {
        "support/client.py": '''
if TYPE_CHECKING:
    from openai import AsyncOpenAI as Bot
MODEL = "gpt-4o-mini"
SYSTEM = "Clasificá el mensaje en envíos, pagos, devoluciones o cuenta."
async def classify(msg, client: "Bot"):
    return await client.chat.completions.create(model=MODEL,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": msg}])
''',
        "support/interface.py": '''
from .client import classify as ask
async def relay(msg, client):
    return await ask(msg, client)
''',
    }
    candidate, = scan_files(files)
    assert candidate["provider"] == "openai" and candidate["model"] == "gpt-4o-mini"
    assert candidate["path"] == "support/client.py" and candidate["line"] == 7
    assert candidate["wrappers"] == ["classify", "relay"]
    assert candidate["task"] == "support_classification"
    assert candidate["confidence"] == "high" and not candidate["dynamic"]
    assert "envios" in candidate["contract"]
    assert "chat.completions.create" in candidate["evidence"]
    assert "Clasificá" not in json.dumps(candidate, ensure_ascii=False)


def test_typescript_alias_factory_and_export():
    files = {
        "src/client.ts": '''
import { Anthropic as Bot } from "@anthropic-ai/sdk"
const makeClient = () => new Bot({ apiKey: "sk-ANT-PRIVATE" })
export const client = makeClient()
''',
        "src/model.tsx": '''
import { client as llm } from "./client";
const model = "claude-sonnet-4-5";
const ask = async (q: string) => await llm.messages.create({model, messages: [{content:q}]});
export async function respond(q: string) {
    return await ask(q);
}
''',
    }
    candidate, = scan_files(files)
    assert candidate["provider"] == "anthropic" and candidate["model"] == "claude-sonnet-4-5"
    assert candidate["line"] == 4 and candidate["path"] == "src/model.tsx"
    assert candidate["wrappers"] == ["ask", "respond"]
    assert "PRIVATE" not in json.dumps(candidate)


def test_nullable_sdk_factory_and_config_default_are_only_review_context():
    files = {
        "service/client.ts": '''
import Bot from "@anthropic-ai/sdk";
let cached: Bot | undefined;
export function connect(): Bot | undefined {
    if (cached) return cached;
    if (!enabled) return undefined;
    cached = new Bot();
    return cached;
}
''',
        "service/main.ts": '''
import { connect } from "./client";
const instance = connect();
if (instance) instance.messages.parse({ model: readModel(), messages: [] });
''',
        "settings.ts": '''
const settings = schema.object({
    ANTHROPIC_MODEL: schema.preprocess(clean, schema.string().default("claude-3-5-sonnet")),
    OPENAI_MODEL: schema.string().default("gpt-4o-mini"),
    OTHER: schema.string().default("sk-PRIVATE"),
});
''',
    }
    row, = scan_files(files)
    assert row["provider"] == "anthropic" and row["evidence"].startswith("anthropic.messages.parse")
    assert row["configured_default"] == "claude-3-5-sonnet"
    assert row["dynamic"] and row["model"] is None and row["confidence"] == "low"
    assert "PRIVATE" not in json.dumps(row)
    files["service/client.ts"] = files["service/client.ts"].replace("Bot | undefined", "Bot | Other")
    assert not scan_files(files)


@pytest.mark.parametrize("other", [
    'schema.string().default("claude-3-opus")', 'schema.string().default("sk-PRIVATE")',
    'schema.string().default("gpt-4o")', 'schema.string().default(getSecret())',
])
def test_multiple_or_unknown_defaults_never_resolve_runtime_parameter(other):
    files = {
        "config.ts": 'const a = {ANTHROPIC_MODEL: schema.string().default("claude-3-5-sonnet")}',
        "settings.ts": 'const b = {ANTHROPIC_MODEL: ' + other + '}',
        "bot.ts": '''
import type SDK from "@anthropic-ai/sdk";
function send(bot: SDK, model: string) {
    return bot.messages.create({model, messages: []});
}
''',
    }
    row, = scan_files(files)
    assert row["dynamic"] and "configured_default" not in row and "PRIVATE" not in json.dumps(row)
    del files["config.ts"]
    if "claude-3-opus" not in other:
        assert "configured_default" not in scan_files(files)[0]


def test_static_model_takes_precedence_over_config_and_ignores_comments():
    files = {
        "config.ts": 'const c = {OPENAI_MODEL: z.string().default("gpt-4o-mini")}',
        "app.ts": '''
import OpenAI from "openai";
const bot = new OpenAI();
// const d = {OPENAI_MODEL: z.string().default("gpt-4o")};
bot.responses.create({model: "gpt-4.1-mini"});
bot.responses.create({model: getModel()});
''',
    }
    fixed, dynamic = scan_files(files)
    assert fixed["model"] == "gpt-4.1-mini" and "configured_default" not in fixed
    assert dynamic["model"] is None and dynamic["configured_default"] == "gpt-4o-mini"


@pytest.mark.parametrize("path,code", [
    ("agent.py", '''
import openai as sdk
client = sdk.OpenAI()
send = client.responses.create
send(model=select_model(), input="private text")
'''),
    ("agent.ts", '''
import SDK from "openai";
const sdk = new SDK();
sdk.responses.create({model: process.env.MODEL, input: "private text"});
'''),
    ("agent.py", '''
from openai import OpenAI as AI
AI().responses.create(model="sk-test-secret", input="private text")
'''),
])
def test_dynamic_models_require_review(path, code):
    call, = scan_files({path: code})
    assert call["model"] is None and call["dynamic"] and call["confidence"] == "low"
    assert "private" not in json.dumps(call)
    assert "sk-test" not in json.dumps(call)


def test_comments_unrelated_names_and_shadowing_are_not_calls():
    assert not scan_files({
        "a.py": '''
# import openai
"""openai.responses.create(model='gpt-4o')"""
from example import OpenAI
OpenAI().responses.create(model="gpt-4o")
client.chat.completions.create(model="gpt-4o")
''',
        "a.ts": '''
import Client from "openai";
// new Client().responses.create({model:"gpt-4o"})
const fake = "client.chat.completions.create({model:'gpt-4o'})";
const client = new Client();
function test(client: Mock) { client.responses.create({model: "gpt-4o"}); }
''',
    })


def test_bad_syntax_and_malicious_literals_do_not_leak_or_execute(tmp_path):
    sentinel = tmp_path / "sentinel"
    warnings = []
    calls = scan_files({
        "bad.py": "openai.(secret",
        "bad.ts": "function broken(",
        "safe.py": f'''
__import__("pathlib").Path({str(sentinel)!r}).touch()
import anthropic as sdk
sdk.Anthropic(api_key="sk-DO-NOT-LEAK").messages.create(
    model="claude-3-5-sonnet", system="Classify this string", messages=[])
''',
    }, warnings=warnings)
    assert not sentinel.exists()
    assert len(warnings) == 2 and len(calls) == 1
    assert "secret" not in str(warnings) and "LEAK" not in str(calls)
    assert calls[0]["task"] == "classification"


def test_untyped_wrapper_in_another_module_and_mixed_providers():
    modules = {
        "llm.py": '''
def ask(client, question):
    return client.responses.create(input=question, model="gpt-4o")
''',
        "ui.py": '''
import llm as language
from openai import AsyncOpenAI
def answer(question):
    return language.ask(AsyncOpenAI(), question)
''',
    }
    result, = scan_files(modules)
    assert result["wrappers"] == ["ask", "answer"]
    modules["ui.py"] += "\nlanguage.ask(Fake(), 'demo')"
    assert not scan_files(modules)


def test_dynamic_spreads_and_conditional_reassignments():
    code = '''
import OpenAI from "openai";
const client = new OpenAI();
let model = "gpt-4o";
if (debug) model = "gpt-4o-mini";
client.responses.create({model});
client.responses.create({model: "gpt-4o", ...options});
client.responses.create({...options, model: "gpt-4o"});
'''
    a, b, c = scan_files({"app.ts": code})
    assert a["dynamic"] and b["dynamic"] and c["model"] == "gpt-4o"


def test_bound_results_and_cycles(monkeypatch):
    import nexo.product.scan as scan
    monkeypatch.setattr(scan, "MAX_CANDIDATES", 2)
    warnings = []
    code = 'import openai\nx = y\ny = x\n' + 'openai.responses.create(model=x)\n' * 3
    assert len(scan_files({"i.py": code}, warnings=warnings)) == 2
    assert len(warnings) == 1
