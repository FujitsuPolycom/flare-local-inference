/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use serde_json::json;

fn oracle(source: &str, context: &Json) -> std::result::Result<String, minijinja::Error> {
    let mut environment = minijinja::Environment::new();
    environment.set_trim_blocks(true);
    environment.set_lstrip_blocks(true);
    environment.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    environment.add_filter("tojson", super::super::json::tojson as fn(_, _) -> _);
    environment.add_test("iterable", |v: &minijinja::Value| {
        !v.is_none() && v.try_iter().is_ok()
    });
    environment.add_test("sequence", |v: &minijinja::Value| {
        use minijinja::value::ValueKind;
        matches!(v.kind(), ValueKind::Seq | ValueKind::Map | ValueKind::String)
    });
    environment.set_formatter(|out, state, value| {
        if value.kind() == minijinja::value::ValueKind::Number && !value.is_integer() {
            if let Some(v) = f64::try_from(value.clone()).ok().filter(|v| v.is_finite()) {
                return out
                    .write_str(&super::super::json::python_float(v))
                    .map_err(|_| minijinja::Error::from(minijinja::ErrorKind::WriteFailure));
            }
        }
        minijinja::escape_formatter(out, state, value)
    });
    environment.add_function(
        "raise_exception",
        |v: minijinja::Value| -> std::result::Result<(), minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                v.to_string(),
            ))
        },
    );
    environment.add_template("chat", source)?;
    environment.get_template("chat")?.render(context)
}

fn compare(source: &str, context: Json) {
    let expected = oracle(source, &context).map_err(|e| e.to_string());
    let actual = CompiledTemplate::compile(source)
        .and_then(|t| t.render(context.as_object().unwrap(), &[]))
        .map(|r| r.text);
    match (expected, actual) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "{source}"),
        (Err(_), Err(_)) => {}
        (a, b) => panic!("{source}\noracle: {a:?}\nowned: {b:?}"),
    }
}

#[test]
fn expressions_and_python_methods_match_minijinja() {
    let context = json!({"s":"  café 👋  ","a":[1,2,3,4],"m":{"z":true,"a":null},"d":{"b":2,"B":3,"a":1},"f":[1e-6,-0.0,1e16,2.5,3.0],"none":null});
    for expr in [
        "1+2*3",
        "(1+2)*3",
        "2**3**2",
        "not 1 == 1",
        "1 if true else 2",
        "1 if false else 2 if true else 3",
        "s|trim",
        "s.strip()",
        "s.lstrip()",
        "s.rstrip()",
        "s.split()",
        "s.split(' ', 2)",
        "s.startswith(' ')",
        "s[-4:]",
        "s[::-1]",
        "a[::-1]",
        "a[1:3]",
        "a[-100:100:2]",
        "a|length",
        "a|join(':')",
        "m.items()",
        "m|items",
        "m.get('missing', 4)",
        "m.z",
        "m['a']",
        "m|tojson",
        "[1, 2]+[3]",
        "missing|default('x')",
        "none|default('x')",
        "none|default('x',true)",
        "missing is defined",
        "missing is iterable",
        "'x' in ['x','y']",
        "'x' not in []",
        "'z' in m",
        "false and missing()",
        "true or missing()",
        "m|tojson(indent=2)",
        "m|tojson(ensure_ascii=true,sort_keys=true,separators=(',',':'))",
        "18446744073709551615|tojson",
        "18446744073709551615",
        "9007199254740993 == 9007199254740992",
        "f[0]",
        "f[1]",
        "f[2]",
        "f[3]",
        "f[4]",
        "m is sequence",
        "s is sequence",
        "none is sequence",
        "d|dictsort",
        "d|dictsort(case_sensitive=true)",
        "d|dictsort(by='value',reverse=true)",
        "['a', 'A', 'b', 'a']|unique|list",
        "['a', 'A', 'b', 'a']|unique(case_sensitive=true)|list",
        "['a', 'A', 'b', 'a']|unique(case_sensitive=true)|list|length",
        "[3, 1, 3, 2, 1]|unique|list",
        "[1, 1]|unique(true)|list",
        "[{'id':'a'}, {'id':'A'}, {'id':'b'}]|unique(attribute='id')|list",
        "['b', 'B', 'a', 'A']|sort(case_sensitive=true)",
        "[{'id':'a'}, {'id':'A'}]|sort(attribute='id',case_sensitive=true)",
        "'a' \"b\" 'c'|upper",
        "['a' 'b', 'c']",
        "-7 // 2",
        "-7 % 2",
        "'x' in {'x': missing}",
        "'x' not in {'x': missing}",
        "[none] == [missing]",
        "[1] == [1.0]",
        "'ab' == ['a', 'b']",
        "{'x': 1, 'x': 2} == {'x': 2}",
    ] {
        compare(&format!("{{{{ {expr} }}}}"), context.clone());
    }
}

#[test]
fn float_text_conversions_use_python_spelling() {
    let template = CompiledTemplate::compile("{{ f|join(' ') }}|{{ f[2]|string }}").unwrap();
    let context = json!({"f":[1e-6,-0.0,1e16,2.5,3.0]});
    assert_eq!(
        template.render(context.as_object().unwrap(), &[]).unwrap().text,
        "1e-06 -0.0 1e+16 2.5 3.0|1e+16"
    );
}

#[test]
fn scopes_macros_captures_and_control_flow_match_minijinja() {
    for source in [
        "{% set x=7 %}{% for i in range(3) %}{{ x }}{% set x=i %}{{ x }}{% endfor %}{{ x }}",
        "{% set ns=namespace(x=[]) %}{% for i in range(3) %}{% set ns.x=ns.x+[i] %}{% endfor %}{{ ns.x }}",
        "{% set ns=namespace(x=[1]) %}{% set alias=ns.x %}{% set ns.x=ns.x+[2] %}{{alias}}/{{ns.x}}",
        "{% for a,b in [('a',1),('b',2)] %}{{a}}:{{b}} {{loop.index}} {{loop.previtem}} {{loop.nextitem}}{% endfor %}",
        "{% for x in [] %}bad{% else %}empty{% endfor %}",
        "{% for x in range(6) if x % 2 == 0 %}{{x}}:{{loop.index}}/{{loop.length}}{% else %}empty{% endfor %}",
        "{% for x in range(4) %}{% if x==1 %}{% continue %}{% endif %}{% if x==3 %}{% break %}{% endif %}{{x}}{% else %}bad{% endfor %}",
        "{% macro f(x, y=3) %}{{x+y}}{% endmacro %}{{f(4)}} {{f(y=2,x=1)}}",
        "{% macro f(n) %}{% if n>0 %}{{n}}{{f(n-1)}}{% endif %}{% endmacro %}{{f(5)}}",
        "{% set x=3 %}{% macro f() %}{{x}}{% set x=4 %}{{x}}{% endmacro %}{{f()}}{{x}}",
        "{% set x=1 %}{% macro f() %}{{x}}{% endmacro %}{% set x=2 %}{{f()}}",
        "{% set x=1 %}{% macro f() %}{{x}}{% endmacro %}{% for x in [2,3] %}{{f()}}{% endfor %}",
        "{% macro f() %}{{g()}}{% endmacro %}{% macro g() %}hello{% endmacro %}{{f()}}",
        "{% set body %}hello {{3}}{% endset %}{{body|upper}}",
        "{% filter upper %}hello {{3}}{% endfilter %}",
        "a\n  {% if true %}\nb\n  {% endif %}\nc\n",
        "a\n {{- 'b' -}} \nc\n",
        "a {# ignored #} b\n",
        "a\r\nb\r\n",
    ] {
        compare(source, json!({}));
    }
}

#[test]
fn marks_are_zero_output_and_cannot_escape_captures() {
    let template = CompiledTemplate::compile(
        "é{% mark %}{% for s in ['a','👋'] %}{{s}}{% mark %}{% endfor %}{% mark 3 %}",
    )
    .unwrap();
    assert_eq!(
        template.render(&Map::new(), &[]).unwrap(),
        RenderedTemplate {
            text: "éa👋".into(),
            ordinary: vec![],
            marks: vec![
                Mark::Byte(2),
                Mark::Byte(3),
                Mark::Byte(7),
                Mark::Position(3)
            ]
        }
    );
    assert_eq!(template.annotation_spans().len(), 3);
    assert!(std::mem::size_of::<Instruction>() <= 16);
    for source in [
        "{% macro f() %}{% mark %}{% endmacro %}",
        "{% set x %}{% mark 1 %}{% endset %}",
        "{% filter trim %}{% mark %}{% endfilter %}",
    ] {
        assert!(
            CompiledTemplate::compile(source)
                .err()
                .unwrap()
                .message
                .contains("root output")
        );
    }
    for position in ["-1", "1.5", "true", "'2'", "missing"] {
        assert!(
            CompiledTemplate::compile(&format!("{{% mark {position} %}}"))
                .unwrap()
                .render(&Map::new(), &[])
                .is_err()
        );
    }
}

#[test]
fn request_state_is_isolated_and_template_is_shareable() {
    let template=CompiledTemplate::compile("{% set ns=namespace(n=0) %}{% for x in messages %}{% set ns.n=ns.n+1 %}{{x}}{% mark %}{% endfor %}{{ns.n}}").unwrap();
    std::thread::scope(|scope| {
        for n in 0..8 {
            let template = &template;
            scope.spawn(move || {
                for _ in 0..32 {
                    let context = json!({"messages":vec!["x";n]});
                    let result = template.render(context.as_object().unwrap(), &[]).unwrap();
                    assert_eq!(result.text, format!("{}{n}", "x".repeat(n)));
                    assert_eq!(result.marks.len(), n);
                }
            });
        }
    });
}

#[test]
fn malformed_inputs_do_not_panic() {
    let alphabet = b"{}%#'\"()[]:,.=+-*/ abc012\n";
    let mut state = 17u64;
    for n in 0..10_000 {
        let source: String = (0..n % 100)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                alphabet[(state >> 32) as usize % alphabet.len()] as char
            })
            .collect();
        let _ = CompiledTemplate::compile(&source);
        let _ = CompiledTemplate::compile(&format!("{{{{{source}}}}}"));
    }
}

#[test]
fn recipe_templates_match_on_messages_tools_images_and_options() {
    let sources = [
        (
            "qwen",
            &crate::template_fixtures::template("qwen38", "chat_template")[..],
        ),
        (
            "step",
            &crate::template_fixtures::template("step5", "chat_template")[..],
        ),
        (
            "glm",
            &crate::template_fixtures::template("glm53", "chat_template")[..],
        ),
        (
            "mimo",
            &crate::template_fixtures::template("mimo_v2", "chat_template")[..],
        ),
        (
            "nemotron",
            &crate::template_fixtures::template("nemotron_h", "chat_template")[..],
        ),
        (
            "kimi",
            include_str!("../../../tests/fixtures/templates/kimi3/chat_template.jinja"),
        ),
        (
            "gemma",
            &crate::template_fixtures::template("gemma4", "chat_template.google")[..],
        ),
        (
            "gemma-e2b-e4b",
            &crate::template_fixtures::template("gemma4", "chat_template.google-e2b-e4b")[..],
        ),
    ];
    let user = json!({"role":"user","content":"  café 世界 👋 a\u{301}\r\n<|im_end|>  "});
    let tools = json!([{"type":"function","function":{"name":"lookup","description":" Find <items> & café. ","parameters":{"type":"object","properties":{"query":{"type":"string","description":"A query"},"count":{"type":"integer","enum":[1,2]}},"required":["query"],"additionalProperties":false}}}]);
    let calls = json!({"role":"assistant","content":"","reasoning_content":"Need two sources.","tool_calls":[
        {"id":"b","type":"function","function":{"name":"lookup","arguments":{"query":"café 世界","count":2,"options":{"x":true,"y":null,"z":[1e-6,-0.0,1e16]}}}},
        {"id":"a","type":"function","function":{"name":"lookup","arguments":{"query":"a\nb"}}}
    ]});
    let mut histories = vec![
        json!([]),
        json!([user]),
        json!([{"role":"system","content":"Be precise."},user]),
        json!([{"role":"system","content":" "},user]),
        json!([user,{"role":"assistant","content":null},user]),
        json!([user,{"role":"assistant","content":"Answer  ","reasoning_content":" Think "},user]),
        json!([user,{"role":"assistant","content":"<think>\nThink\n</think>\nAnswer"},user]),
        json!([user,{"role":"system","content":"Inline"},user]),
        json!([user,calls,{"role":"tool","tool_call_id":"a","name":"lookup","content":"second"},{"role":"tool","tool_call_id":"b","name":"lookup","content":"first"}]),
        json!([user,calls,{"role":"tool","name":"lookup","content":[{"id":"a","output":"second"},{"id":"b","output":"first"}]}]),
    ];
    for content in [
        Json::Null,
        json!(42),
        json!({"text":"map content"}),
        json!([{"type":"text","text":"A"},{"type":"text","text":"B"}]),
        json!([{"type":"image"},{"type":"text","text":"Describe <|open|>"},{"type":"image_url","image_url":{"url":"fixture://image"}}]),
        json!([{"type":"audio"}]),
        json!(["text", "blocks"]),
    ] {
        histories.push(json!([{"role":"user","content":content}]));
    }
    let options = [
        json!({}),
        json!({"tools":tools}),
        json!({"enable_thinking":false}),
        json!({"enable_thinking":true}),
        json!({"preserve_thinking":true}),
        json!({"preserve_thinking":false,"truncate_history_thinking":true,"clear_thinking":true}),
        json!({"reasoning_effort":"low"}),
        json!({"reasoning_effort":"max"}),
        json!({"reasoning_effort":"invalid"}),
        json!({"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"x":{"type":"integer"}}}}}}),
        json!({"tool_choice":"required","tools":tools}),
        json!({"tool_choice":"none"}),
        json!({"add_generation_prompt":false}),
    ];
    for (name, source) in sources {
        let compiled = CompiledTemplate::compile(source).unwrap();
        let mut unmarked = source.to_owned();
        for span in compiled.annotation_spans().iter().rev() {
            unmarked.replace_range(span.clone(), "");
        }
        for (h, history) in histories.iter().enumerate() {
            for (o, option) in options.iter().enumerate() {
                let mut context = json!({"messages":history,"tools":null,"documents":null,"bos_token":"<s>","eos_token":"</s>","add_generation_prompt":true});
                context
                    .as_object_mut()
                    .unwrap()
                    .extend(option.as_object().unwrap().clone());
                let expected = oracle(&unmarked, &context);
                let actual = compiled.render(context.as_object().unwrap(), &[]);
                match (expected, actual) {
                    (Ok(expected), Ok(actual)) => {
                        assert_eq!(actual.text, expected, "{name}: history {h}, options {o}")
                    }
                    (Err(_), Err(_)) => {}
                    (expected, actual) => panic!(
                        "{name}: history {h}, options {o}\noracle: {expected:?}\nowned: {actual:?}"
                    ),
                }
            }
        }
    }
}

#[test]
fn block_hint_marks_follow_string_output() {
    let context = json!({"messages":[{"content":[{"text":"history"},{"text":"action"}]}]});
    for (source, marked) in [
        (
            "{% for block in messages[0].content %}{{ block.text }}{% endfor %}",
            true,
        ),
        (
            "{% macro body() %}{{ messages[0].content[0].text }}{% endmacro %}{{ body() }}action",
            true,
        ),
        (
            "{% set body %}{{ messages[0].content[0].text }}{% endset %}{{ body }}action",
            true,
        ),
        (
            "{% macro body() %}{{ messages[0].content[0].text }}{% endmacro %}{% set text = body() %}{{ text }}action",
            true,
        ),
        (
            "{{ messages[0].content[0].text + messages[0].content[1].text }}",
            true,
        ),
        (
            "{{ messages[0].content[0].text|upper|lower }}action",
            false,
        ),
    ] {
        let rendered = CompiledTemplate::compile(source)
            .unwrap()
            .render(context.as_object().unwrap(), &[(0, 1)])
            .unwrap();
        assert_eq!(rendered.text, "historyaction");
        assert_eq!(
            rendered.marks,
            if marked { vec![Mark::Hint(7)] } else { vec![] }
        );
    }
}

#[test]
fn block_hints_preserve_byte_offsets_through_captures_trim_and_concatenation() {
    let context = json!({"messages":[{"content":[{"text":" \té你好  "},{"text":" tail "}]}]});
    let template = CompiledTemplate::compile(concat!(
        "{% macro body() %}{% for part in messages[0].content %}{{ part.text }}{% endfor %}{% endmacro %}",
        "{% set text = body()|trim %}{{ '<' + text + '>' }}",
    ))
    .unwrap();
    let rendered = template
        .render(context.as_object().unwrap(), &[(0, 1)])
        .unwrap();
    assert_eq!(rendered.text, "<é你好   tail>");
    assert_eq!(rendered.marks, [Mark::Hint("<é你好  ".len())]);
    let identical = json!({"messages":[{"content":[{"text":"same"},{"text":"same"}]}]});
    let rendered = template
        .render(identical.as_object().unwrap(), &[(0, 2)])
        .unwrap();
    assert_eq!(rendered.text, "<samesame>");
    assert_eq!(rendered.marks, [Mark::Hint("<samesame".len())]);
}

#[test]
fn checkpoint_hints_are_dropped_by_operations_that_return_part_of_a_string() {
    let hints = |content: &str, expression: &str| {
        let context = json!({"messages":[{"content":content}]});
        CompiledTemplate::compile(&format!("{{{{ {expression} }}}}"))
            .unwrap()
            .render(context.as_object().unwrap(), &[(0, 1)])
            .unwrap()
            .marks
            .iter()
            .filter(|mark| matches!(mark, Mark::Hint(_)))
            .count()
    };
    for (expression, expected) in [
        ("messages[0].content", 1),
        ("messages[0].content|trim", 1),
        ("messages[0].content.split('</think>')[0]", 0),
        ("messages[0].content.split('</think>')[-1]", 0),
        ("messages[0].content.rsplit('</think>', 1)[1]", 0),
        ("messages[0].content.split()[0]", 0),
        ("messages[0].content.strip()", 0),
        ("messages[0].content.lstrip()", 0),
        ("messages[0].content.rstrip()", 0),
        ("messages[0].content[0]", 0),
        ("messages[0].content[2:]", 0),
        ("messages[0].content|list|join", 0),
        ("[messages[0].content]|join(',')", 0),
    ] {
        let content = "reasoning</think>\n answer \n";
        assert_eq!(hints(content, expression), expected, "{expression}");
    }
    // A result that is the whole message string is not the hinted string.
    for expression in ["strip()", "split()[0]", "split(',')[0]", "[0]", "[0:]"] {
        let expression = format!("messages[0].content.{expression}").replace(".[", "[");
        assert_eq!(hints("a", &expression), 0, "{expression}");
    }
    for expression in ["messages[0].content|first", "messages[0].content|last"] {
        assert_eq!(hints("a", expression), 0, "{expression}");
    }
}

#[test]
fn block_hints_survive_mapping_get_and_sequence_first_last_before_string_ops() {
    let context = json!({
        "messages": [{
            "content": [
                {"type": "text", "text": "  history  "},
                {"type": "text", "text": "tail"}
            ]
        }]
    });
    for (source, expected_text, expected_marks) in [
        // Gemma-4 accumulation pattern: dict.get('text') | default('') concatenated onto a namespace string.
        (
            "{% set ns = namespace(s='') %}{% for part in messages[0].content %}{% set ns.s = ns.s + (part.get('text') | default('')) %}{% endfor %}{{ ns.s }}",
            "  history  tail",
            vec![Mark::Hint("  history  ".len())],
        ),
        (
            "{{ (messages[0].content[0].get('text', '') | trim) ~ messages[0].content[1].get('text', '') }}",
            "historytail",
            vec![Mark::Hint("history".len())],
        ),
        (
            "{{ messages[0].content[0].get('text', '') | replace('his', 'HIS') }}{{ messages[0].content[1].get('text', '') }}",
            "  HIStory  tail",
            vec![Mark::Hint("  HIStory  ".len())],
        ),
        (
            "{{ messages[0].content[0].get('missing', 'fallback') ~ messages[0].content[1].get('text', '') }}",
            "fallbacktail",
            vec![],
        ),
    ] {
        let rendered = CompiledTemplate::compile(source)
            .unwrap()
            .render(context.as_object().unwrap(), &[(0, 1)])
            .unwrap();
        assert_eq!(rendered.text, expected_text, "{source}");
        assert_eq!(rendered.marks, expected_marks, "{source}");
    }
    let string_parts = json!({"messages": [{"content": "  history  "}]});
    let from_values = CompiledTemplate::compile(
        "{{ (messages[0].values() | first | trim) ~ '!' }}",
    )
    .unwrap()
    .render(string_parts.as_object().unwrap(), &[(0, 1)])
    .unwrap();
    assert_eq!(from_values.text, "history!");
    assert_eq!(from_values.marks, vec![Mark::Hint("history".len())]);
}

#[test]
fn recipe_defaults_are_controls_and_request_values_are_ordinary() {
    let context = json!({
        "bos_token": "<s>",
        "extras": ["<a>", {"key": "<b>"}],
        "overridden": "<c>",
        "messages": [{"content": "<d>"}],
    });
    let rendered = CompiledTemplate::compile(
        "{{ bos_token }}{{ extras[0] }}{% for key, text in extras[1].items() %}{{ text }}{% endfor %}\
         {{ overridden }}{{ messages[0].content }}",
    )
    .unwrap()
    .render_with_defaults(context.as_object().unwrap(), &[], &["bos_token", "extras"])
    .unwrap();
    assert_eq!(rendered.text, "<s><a><b><c><d>");
    assert_eq!(rendered.ordinary, [9..15]);
}

#[test]
fn qwen_content_macro_keeps_hints_only_when_its_result_is_emitted() {
    let context = json!({"messages":[{"role":"user","content":[
        {"type":"text","text":"  Earlier history.\n"},
        {"type":"text","text":"Newest action."}]}],
        "enable_thinking":false,"add_generation_prompt":true});
    let template = CompiledTemplate::compile(&crate::template_fixtures::template("qwen38", "chat_template")[..])
    .unwrap();
    let plain = template.render(context.as_object().unwrap(), &[]).unwrap();
    let marked = template
        .render(context.as_object().unwrap(), &[(0, 1)])
        .unwrap();
    assert_eq!(marked.text, plain.text);
    let hints: Vec<_> = marked
        .marks
        .into_iter()
        .filter(|mark| matches!(mark, Mark::Hint(_)))
        .collect();
    assert_eq!(hints, [Mark::Hint(plain.text.find("Newest action.").unwrap())]);
}

#[test]
fn huggingface_generation_annotations_preserve_text_and_message_marks() {
    let rendered = CompiledTemplate::compile("A{% generation %}{{ text }}{% endgeneration %}{% mark %}B")
        .unwrap().render(json!({"text":"café 世界"}).as_object().unwrap(), &[]).unwrap();
    assert_eq!(rendered.text, "Acafé 世界B");
    assert_eq!(rendered.marks, vec![super::Mark::Byte("Acafé 世界".len())]);
}

#[test]
fn boolean_identity_tests_accept_bare_and_parenthesized_arguments() {
    compare("{{ a is sameas false }} {{ b is not sameas false }} {{ a is sameas(false) }}",
        json!({"a":false,"b":true}));
}

#[test]
fn strftime_now_is_defined_and_uses_local_calendar_time() {
    let source = "{% if strftime_now is defined %}{{ strftime_now('%Y-%m-%d') }}{% endif %}";
    let rendered = CompiledTemplate::compile(source).unwrap().render(&serde_json::Map::new(), &[]).unwrap();
    assert_eq!(rendered.text.len(), 10);
    assert_eq!(&rendered.text[4..5], "-");
    assert_eq!(&rendered.text[7..8], "-");
}

#[test]
fn literal_replacement_maps_hints_and_drops_cuts_inside_replaced_spans() {
    for (first, second, expected) in [("a", "bc", None), ("abc", "tail", Some(1)), ("café", "abc", Some(5))] {
        let context=json!({"messages":[{"content":[{"type":"text","text":first},{"type":"text","text":second}]}]});
        let template=CompiledTemplate::compile("{% set body %}{{ messages[0].content[0].text }}{{ messages[0].content[1].text }}{% endset %}{{ body|replace('abc','X') }}").unwrap();
        let rendered=template.render(context.as_object().unwrap(), &[(0,1)]).unwrap();
        assert_eq!(rendered.text,format!("{first}{second}").replace("abc","X"));
        assert_eq!(rendered.marks,expected.map(super::Mark::Hint).into_iter().collect::<Vec<_>>());
    }
}

#[test]
fn json_object_members_preserves_literals_order_and_duplicate_keys() {
    let source = r#" {"z":1e2,"a":[1,  2],"z":-0,"obj":{ "b" : false },"s":"café\n\u4e16","nil":null} "#;
    let template = CompiledTemplate::compile("{{ json_object_members(source) | tojson(ensure_ascii=false) }}").unwrap();
    let context = json!({"source": source});
    let rendered = template.render(context.as_object().unwrap(), &[]).unwrap();
    let members: Json = serde_json::from_str(&rendered.text).unwrap();
    assert_eq!(members, json!([
        ["z",100.0,"1e2"], ["a",[1,2],"[1,  2]"], ["z",-0.0,"-0"],
        ["obj",{"b":false},"{ \"b\" : false }"], ["s","café\n世",r#""café\n\u4e16""#], ["nil",null,"null"]
    ]));
    for source in ["[]", "null", "1", "{", "{\"x\":1} trailing", "{\"x\":}"] {
        let context = json!({"source":source});
        assert!(template.render(context.as_object().unwrap(), &[]).is_err(), "{source}");
    }
    assert!(CompiledTemplate::compile("{{ json_object_members([]) }}").unwrap().render(&Map::new(), &[]).is_err());
}

/// Every occurrence of `marker` in the rendered text must lie in request text.
fn assert_ordinary(rendered: &RenderedTemplate, marker: &str, label: impl std::fmt::Display) {
    for (start, _) in rendered.text.match_indices(marker) {
        assert!(
            rendered.ordinary.iter().any(|r| start < r.end && start + marker.len() > r.start),
            "{label}, byte={start}: {:?}",
            &rendered.text[start.saturating_sub(30)..start + marker.len()]
        );
    }
}

#[test]
fn request_keys_and_builtin_results_keep_provenance() {
    let marker = "<|image|>";
    let context = json!({"key":marker,"object":{marker:"x"},"text":"{\"<|image|>\": {\"<|image|>\": \"x\"}}"});
    for expression in [
        "(object|items)[0][0]",
        "(object|dictsort)[0][0]",
        "object.keys()[0]",
        "object.items()[0][0]",
        "(text|fromjson|items)[0][0]",
        "((text|fromjson)[key]|items)[0][0]",
        "{object: 1}",
        "{object: 1}|tojson",
        "({object: 1}|items|first)[0]",
        "{[key]: 1}",
        "{key: none}|items",
        "{key: none}|list",
        "{key: none}|tojson",
        "namespace(object)",
        "[key, '<|image|>']|trim",
        "[key, '<|image|>']|string",
        "json_object_members(text)",
    ] {
        let rendered = CompiledTemplate::compile(&format!("{{{{ {expression} }}}}"))
            .unwrap()
            .render(context.as_object().unwrap(), &[])
            .unwrap();
        assert!(rendered.text.contains(marker), "{expression}");
        assert_ordinary(&rendered, marker, expression);
    }
}

#[test]
fn sliced_request_text_coalesces_ordinary_ranges() {
    let context = json!({"body":"x".repeat(1000)});
    let rendered = CompiledTemplate::compile("{{ body[:0] }}{{ body[1:] }}")
        .unwrap().render(context.as_object().unwrap(), &[]).unwrap();
    assert_eq!(rendered.ordinary, vec![0..999]);
}

/// Runs filters, methods and builtin functions over operands that mix template text
/// (`<control>`) with request text (`<|image|>`). The first run takes the request text from the
/// context; the second spells the same bytes as a template literal.
///
/// An exact builtin returns its operands' own characters: request characters stay ordinary and
/// template characters do not. Any other builtin marks its whole result ordinary. With
/// template text alone, nothing is ordinary in either case.
#[test]
fn builtins_keep_provenance_over_mixed_operands() {
    let context = json!({"r": "<|image|>"});
    // Each expression names its operands `{m}` (a string), `{l}` (a list) and `{d}` (a mapping),
    // which mix `<control>` text with the request text `{r}`.
    let expand = |expression: &str, request: &str| {
        expression
            .replace("{m}", "('<control>' + {r} + '</control>')")
            .replace("{l}", "['<control>', {r}, '</control>']")
            .replace("{d}", "{'<control>': {r}}")
            .replace("{r}", request)
    };
    let render = |expression: &str, request: &str| {
        CompiledTemplate::compile(&format!("{{{{ {} }}}}", expand(expression, request)))
            .unwrap_or_else(|error| panic!("{expression}: {error}"))
            .render(context.as_object().unwrap(), &[])
            .unwrap_or_else(|error| panic!("{expression}: {error}"))
    };
    let overlaps = |rendered: &RenderedTemplate, at: usize, length: usize| {
        rendered.ordinary.iter().any(|r| at < r.end && at + length > r.start)
    };
    // (expression, whether the result still holds the template's `<control>`)
    let exact = [
        ("{m}|safe", true),
        ("{m}|trim", true),
        ("{m}|string", true),
        ("{m}|default('unused')", true),
        ("{m}|d('unused')", true),
        ("'bad'|int({m})", true),
        ("{r}|int({m})", true),
        ("{l}|join", true),
        ("{l}|join(',')", true),
        ("{l}|list|join", true),
        ("{l}|sort|join", true),
        ("{l}|unique|join", true),
        ("([{r}, '<control>']|last) + ([{r}, '<control>']|first)", true),
        ("{d}|items|first|join", true),
        ("{d}|dictsort|first|join", true),
        ("({m}).strip()", true),
        ("({m}).lstrip()", true),
        ("({m}).rstrip()", true),
        ("({m}).split('!')|join", true),
        ("({m}).rsplit('!', 1)|join", true),
        ("({m}).split('<control>')|join", false),
        ("({d}).get('<control>')", false),
        ("(({d}).keys()|first) + (({d}).values()|first)", true),
        ("({d}).items()|first|join", true),
        ("dict(a={m}).a", true),
        ("namespace(a={m}).a", true),
        ("{m}|replace('x', 'y')", true),
        ("({m}).replace('x', 'y')", true),
    ];
    for (expression, control) in exact {
        let rendered = render(expression, "r");
        assert!(rendered.text.contains("<|image|>"), "{expression}: {rendered:?}");
        assert_eq!(rendered.text.contains("<control>"), control, "{expression}: {rendered:?}");
        for (at, _) in rendered.text.match_indices("<control>") {
            assert!(!overlaps(&rendered, at, "<control>".len()), "{expression}: {rendered:?}");
        }
        for (at, _) in rendered.text.match_indices("<|image|>") {
            assert!(overlaps(&rendered, at, "<|image|>".len()), "{expression}: {rendered:?}");
        }
        let literal = render(expression, "'<|image|>'");
        assert_eq!(literal.text, rendered.text, "{expression}");
        assert!(literal.ordinary.is_empty(), "{expression}: {literal:?}");
    }
    let whole = [
        "{m}|upper",
        "{m}|lower",
        "{m}|capitalize",
        "({m}).upper()",
        "({m}).lower()",
        "({m}).capitalize()",
        "{l}|string",
        "{l}|tojson",
        "{m}|tojson",
        "{d}|tojson",
        "('\"' + {r} + '\"')|fromjson",
        "json_object_members('{\"k\": \"' + {r} + '\"}')|first|join",
    ];
    for expression in whole {
        let rendered = render(expression, "r");
        let mut covered = vec![false; rendered.text.len()];
        for range in &rendered.ordinary {
            covered[range.clone()].fill(true);
        }
        assert!(!covered.is_empty() && covered.iter().all(|byte| *byte), "{expression}: {rendered:?}");
        let literal = render(expression, "'<|image|>'");
        assert_eq!(literal.text, rendered.text, "{expression}");
        assert!(literal.ordinary.is_empty(), "{expression}: {literal:?}");
    }
}

#[test]
fn exact_string_operations_preserve_template_controls() {
    let context = json!({"body":"  é<|image|>  "});
    for expression in [
        "['<control>', body|trim, '</control>']|join",
        "['<control>', body|trim, '<control>', '</control>']|unique|join",
        "['<control>', body|trim, '</control>']|sort|join",
        "('<control>' + body + '</control>').strip()",
        "('<control>' + body + '</control>').split('!')[0]",
        "('<control>' + body + '</control>')[:]",
        "dict(body=body, control='<control>').get('control') + body",
    ] {
        let rendered = CompiledTemplate::compile(&format!("{{{{ {expression} }}}}"))
            .unwrap()
            .render(context.as_object().unwrap(), &[])
            .unwrap();
        let marker = rendered.text.find("<|image|>").unwrap();
        assert!(
            rendered.ordinary.iter().any(|r| r.contains(&marker)),
            "{expression}"
        );
        assert!(
            !rendered
                .ordinary
                .iter()
                .any(|r| r.start < "<control>".len()),
            "{expression}: {rendered:?}"
        );
    }
}

#[test]
fn prepared_templates_mark_request_strings_and_object_keys_ordinary() {
    let marker = "<|image|>";
    fn mutations(value: &Json, marker: &str) -> Vec<Json> {
        let mut cases = Vec::new();
        match value {
            Json::String(_) => cases.push(json!(marker)),
            Json::Array(values) => {
                for (index, value) in values.iter().enumerate() {
                    for replacement in mutations(value, marker) {
                        let mut copy = values.clone();
                        copy[index] = replacement;
                        cases.push(Json::Array(copy));
                    }
                }
            }
            Json::Object(values) => {
                for (key, value) in values {
                    let mut copy = values.clone();
                    copy.remove(key);
                    copy.insert(marker.into(), value.clone());
                    cases.push(Json::Object(copy));
                    for replacement in mutations(value, marker) {
                        let mut copy = values.clone();
                        copy.insert(key.clone(), replacement);
                        cases.push(Json::Object(copy));
                    }
                }
            }
            _ => {}
        }
        cases
    }
    for (recipe, name, _) in PREPARED_TEMPLATES {
        let compiled =
            CompiledTemplate::compile(&crate::template_fixtures::template(recipe, name)).unwrap();
        for serialized in [false, true] {
            if serialized && !matches!(recipe, "step5" | "mimo_v2") {
                continue;
            }
            let context = prepared_context(marker, serialized);
            // Mutate structural fields too: invalid requests may fail template validation.
            for mutated in mutations(&context, marker) {
                if let Ok(rendered) = compiled.render(mutated.as_object().unwrap(), &[]) {
                    assert_ordinary(&rendered, marker, format!("{recipe}/{name}, context={mutated}"));
                }
            }
            let rendered = compiled.render(context.as_object().unwrap(), &[]).unwrap();
            assert_ordinary(&rendered, marker, format!("{recipe}/{name}, serialized={serialized}"));
            let count = rendered.text.matches(marker).count();
            assert!(count >= 5, "{recipe}/{name}: only {count} markers emitted");
        }
    }
}

/// Request text that spells no control leaves every control the template writes outside the
/// ordinary ranges, so an ordinary request tokenizes as it does without provenance. A builtin that
/// mixes template controls with request text and marks the whole result ordinary fails here.
#[test]
fn prepared_templates_keep_their_own_controls_for_ordinary_requests() {
    for (recipe, name, controls) in PREPARED_TEMPLATES {
        let compiled =
            CompiledTemplate::compile(&crate::template_fixtures::template(recipe, name)).unwrap();
        for serialized in [false, true] {
            if serialized && !matches!(recipe, "step5" | "mimo_v2") {
                continue;
            }
            let context = prepared_context("plain", serialized);
            let rendered = compiled.render(context.as_object().unwrap(), &[]).unwrap();
            assert!(!rendered.ordinary.is_empty(), "{recipe}/{name}: no request text recorded");
            let mut written = 0;
            for control in controls {
                for (at, _) in rendered.text.match_indices(control) {
                    written += 1;
                    assert!(
                        !crate::frontend::overlaps_ordinary(&rendered.ordinary, at, at + control.len()),
                        "{recipe}/{name}: {control} at {at} is ordinary in {rendered:?}"
                    );
                }
            }
            assert!(written >= 4, "{recipe}/{name}: only {written} controls written");
        }
    }
}

/// Prepared templates, with the control spellings each one writes for the roles, reasoning and
/// tool calls of `prepared_context` (the markers of the recipe contracts, and the other added
/// tokens the template emits).
const PREPARED_TEMPLATES: [(&str, &str, &[&str]); 10] = [
    ("glm53", "chat_template", &["<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("qwen38", "chat_template", &["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("step5", "chat_template", &["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("mimo_v2", "chat_template", &["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("mimo_v2", "chat_template.flash-rl", &["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("minimax_m3", "chat_template", &["]~b]", "]~!b[", "[e~[", "<mm:think>", "</mm:think>", "<tool_call>", "</tool_call>"]),
    ("nemotron_h", "chat_template", &["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("gemma4", "chat_template.google", &["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>"]),
    ("gemma4", "chat_template.google-e2b-e4b", &["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>"]),
    ("hy4_flash", "chat_template", &["<｜hy_start:opensource｜>", "<｜hy_middle:opensource｜>", "<｜hy_end:opensource｜>", "<think:opensource>", "</think:opensource>", "<tool_calls:opensource>", "</tool_calls:opensource>", "<tool_call:opensource>", "</tool_call:opensource>", "<arg_key:opensource>", "</arg_key:opensource>", "<arg_value:opensource>", "</arg_value:opensource>"]),
];

/// A conversation, tools and documents in which every request string is `marker`.
fn prepared_context(marker: &str, serialized: bool) -> Json {
    let tools = json!([{"type":"function","function":{"name":marker,"description":marker,
        "parameters":{"type":"object","properties":{marker:{"type":"string","description":marker,"enum":[marker]}},"required":[marker]}}}]);
    let mut arguments = json!({marker:marker,"nested":{marker:null}});
    if serialized {
        arguments = Json::String(arguments.to_string());
    }
    json!({"messages":[
        {"role":"system","content":marker},
        {"role":"user","content":marker},
        {"role":"assistant","content":marker,"reasoning_content":marker,"tool_calls":[
            {"id":marker,"type":"function","function":{"name":marker,"arguments":arguments}}]},
        {"role":"tool","tool_call_id":marker,"name":marker,"content":marker},
        {"role":"user","content":[{"type":"text","text":marker}]}],
        "tools":tools,"documents":[{"title":marker,"text":marker}],
        "bos_token":"<s>","eos_token":"</s>","add_generation_prompt":true,"preserve_thinking":true})
}

/// A fork closes the pending tool call and opens its assignment with a user message, so every
/// prepared template must keep the reasoning its parent's prompt already holds.
#[test]
fn retained_reasoning_options_keep_the_prompt_a_fork_extends() {
    let call = |plan: &str| {
        json!({"role":"assistant","content":"","reasoning_content":plan,"tool_calls":[
            {"id":"call","type":"function","function":{"name":"scout","arguments":{"question":"where"}}}]})
    };
    let result = json!({"role":"tool","tool_call_id":"call","name":"scout","content":"active"});
    let tools = json!([{"type":"function","function":{"name":"scout","description":"Search",
        "parameters":{"type":"object","properties":{"question":{"type":"string"}},"required":["question"]}}}]);
    let first_round = vec![
        json!({"role":"system","content":"Be precise."}),
        json!({"role":"user","content":"Fix the bug"}),
    ];
    let mut second_round = first_round.clone();
    second_round.extend([call("First plan"), result.clone()]);

    let mut dropped_by_default = Vec::new();
    for (recipe, name, _) in PREPARED_TEMPLATES {
        let template =
            CompiledTemplate::compile(&crate::template_fixtures::template(recipe, name)).unwrap();
        let render = |messages: &[Json], retain: bool| {
            let mut context = json!({"messages":messages,"tools":tools,"documents":null,
                "bos_token":"<s>","eos_token":"</s>","add_generation_prompt":true,"enable_thinking":true});
            if retain {
                for (option, value) in crate::frontend::RETAINED_REASONING_OPTIONS {
                    context[option] = value.into();
                }
            }
            template
                .render(context.as_object().unwrap(), &[])
                .unwrap()
                .text
        };
        for parent in [&first_round, &second_round] {
            let mut fork = parent.clone();
            fork.extend([
                call("Next plan"),
                result.clone(),
                json!({"role":"user","content":"Your assignment"}),
            ]);
            assert!(
                render(&fork, true).starts_with(&render(parent, true)),
                "{recipe}/{name}: a fork rewrites its parent's prompt"
            );
            if !render(&fork, false).starts_with(&render(parent, false)) {
                dropped_by_default.push(recipe);
            }
        }
    }
    // Without a template that drops reasoning by default, the assertion above proves nothing.
    assert!(!dropped_by_default.is_empty());
}

#[test]
fn string_format_supports_positional_keyword_escapes_and_provenance() {
    let context = json!({"tag": ":opensource", "user": "alice", "n": 42});
    for (source, expected) in [
        ("{{ '<think{}>'.format(tag) }}", "<think:opensource>"),
        ("{{ '{1}-{0}'.format('a', 'b') }}", "b-a"),
        ("{{ '{name}:{count}'.format(name=user, count=n) }}", "alice:42"),
        ("{{ '{{literal}} {}'.format(tag) }}", "{literal} :opensource"),
        ("{{ '{} {}'.format('x', 'y') }}", "x y"),
    ] {
        let compiled = CompiledTemplate::compile(source).unwrap();
        let rendered = compiled.render(context.as_object().unwrap(), &[]).unwrap();
        assert_eq!(rendered.text, expected, "{source}");
    }
    for bad in [
        "{{ '{} {}'.format('only_one') }}",
        "{{ '{0} {}'.format('a', 'b') }}",
        "{{ '{} {0}'.format('a', 'b') }}",
        "{{ '{missing}'.format(x=1) }}",
        "{{ '{unclosed'.format(1) }}",
        "{{ 'stray}'.format() }}",
        "{{ '{:d}'.format(1) }}",
        "{{ '{!r}'.format('x') }}",
        "{{ '{+0}'.format('x') }}",
        "{{ '{a.b}'.format(a={'b': 1}) }}",
        "{{ '{0[0]}'.format(['x']) }}",
    ] {
        let compiled = CompiledTemplate::compile(bad).unwrap();
        assert!(compiled.render(context.as_object().unwrap(), &[]).is_err(), "{bad}");
    }
    // Template literal parts remain non-ordinary while request-supplied arguments stay ordinary.
    let compiled = CompiledTemplate::compile(
        "{%- set HYTK = ':opensource' -%}{{ '<think{}>'.format(HYTK) }}{{ '[{}]'.format(user) }}",
    )
    .unwrap();
    let rendered = compiled.render(context.as_object().unwrap(), &[]).unwrap();
    assert_eq!(rendered.text, "<think:opensource>[alice]");
    let think_end = "<think:opensource>".len();
    assert!(!crate::frontend::overlaps_ordinary(&rendered.ordinary, 0, think_end));
    let alice_start = rendered.text.find("alice").unwrap();
    assert!(crate::frontend::within_ordinary(&rendered.ordinary, alice_start, alice_start + 5));
    assert!(!crate::frontend::overlaps_ordinary(&rendered.ordinary, think_end, think_end + 1));

    // Receiver formatting drops receiver checkpoint hints (matching split/strip), while whole
    // substituted message arguments keep their checkpoint hints (matching concatenation).
    let hinted_ctx = json!({"messages":[{"content":"a{}b"}]});
    let receiver_formatted = CompiledTemplate::compile("{{ messages[0].content.format('x') }}")
        .unwrap()
        .render(hinted_ctx.as_object().unwrap(), &[(0, 1)])
        .unwrap();
    assert_eq!(receiver_formatted.text, "axb");
    assert_eq!(
        receiver_formatted.marks.iter().filter(|m| matches!(m, Mark::Hint(_))).count(),
        0
    );
    let arg_formatted = CompiledTemplate::compile("{{ '<u:{}>'.format(messages[0].content) }}")
        .unwrap()
        .render(hinted_ctx.as_object().unwrap(), &[(0, 1)])
        .unwrap();
    assert_eq!(arg_formatted.text, "<u:a{}b>");
    assert_eq!(
        arg_formatted.marks.iter().filter(|m| matches!(m, Mark::Hint(_))).count(),
        1
    );
}

#[test]
fn integer_floor_division_and_modulo_match_python_and_float_semantics() {
    let context = json!({});
    let render = |expr: &str| {
        CompiledTemplate::compile(&format!("{{{{ {expr} }}}}"))
            .unwrap()
            .render(context.as_object().unwrap(), &[])
            .unwrap()
            .text
    };
    for (a, b, expected_div, expected_rem) in [
        (7_i64, 3_i64, "2", "1"),
        (7, -2, "-4", "-1"),
        (-7, 2, "-4", "1"),
        (-7, -2, "3", "-1"),
        (-7, 3, "-3", "2"),
        (6, -2, "-3", "0"),
        (-6, 2, "-3", "0"),
    ] {
        assert_eq!(render(&format!("{a} // {b}")), expected_div, "{a} // {b}");
        assert_eq!(render(&format!("{a} % {b}")), expected_rem, "{a} % {b}");
    }
    assert_eq!(render("7 // -2"), "-4");
    assert_eq!(render("7.0 // -2.0"), "-4.0");
    assert_eq!(render("7 % -2"), "-1");
    assert_eq!(render("7.0 % -2.0"), "-1.0");
    assert_eq!(render("(-9223372036854775807 - 1) % -1"), "0");
}

#[test]
fn mapping_membership_checks_key_presence_even_when_value_is_undefined() {
    let context = json!({"obj": {"present": null}});
    let render = |expr: &str| {
        CompiledTemplate::compile(&format!("{{{{ {expr} }}}}"))
            .unwrap()
            .render(context.as_object().unwrap(), &[])
            .unwrap()
            .text
    };
    assert_eq!(render("'x' in {'x': missing}"), "True");
    assert_eq!(render("'x' not in {'x': missing}"), "False");
    assert_eq!(render("'y' in {'x': missing}"), "False");
    assert_eq!(render("'x' in {'x': none}"), "True");
    assert_eq!(render("'present' in obj"), "True");
    assert_eq!(render("'absent' in obj"), "False");
}

#[test]
fn container_equality_uses_structural_value_semantics() {
    let context = json!({
        "obj_int": {"k": 1, "b": 2},
        "obj_int_reordered": {"b": 2.0, "k": 1},
        "obj_none": {"k": null},
        "arr": [1, 2],
    });
    let render = |source: &str| {
        CompiledTemplate::compile(source)
            .unwrap()
            .render(context.as_object().unwrap(), &[])
            .unwrap()
            .text
    };
    assert_eq!(render("{{ [none] == [missing] }}"), "False");
    assert_eq!(render("{{ {'k': none} == {'k': missing} }}"), "False");
    assert_eq!(render("{{ obj_none == {'k': missing} }}"), "False");
    assert_eq!(render("{{ [1] == [1.0] }}"), "True");
    assert_eq!(render("{{ arr == [1.0, 2] }}"), "True");
    assert_eq!(render("{{ [1.0, 2] == arr }}"), "True");
    assert_eq!(render("{{ arr == arr }}"), "True");
    assert_eq!(render("{{ [9007199254740993] == [9007199254740992.0] }}"), "False");
    assert_eq!(render("{{ [9007199254740992] == [9007199254740992.0] }}"), "True");
    assert_eq!(render("{{ obj_int == obj_int_reordered }}"), "True");
    assert_eq!(render("{{ obj_int == {'b': 2, 'k': 1.0} }}"), "True");
    assert_eq!(render("{{ {'b': 2, 'k': 1.0} == obj_int }}"), "True");
    assert_eq!(render("{{ {'k': 1} == {'k': true} }}"), "True");
    assert_eq!(render("{{ 'ab' == ['a', 'b'] }}"), "False");
    assert_eq!(render("{{ ['a', 'b'] == 'ab' }}"), "False");
    assert_eq!(
        render("{% macro m1() %}a{% endmacro %}{% macro m2() %}b{% endmacro %}{{ [m1] == [m2] }}|{{ [m1] == [m1] }}"),
        "False|True"
    );
    assert_eq!(render("{{ [strftime_now] == [strftime_now] }}"), "True");
    assert_eq!(render("{{ {'x': 1, 'x': 2} == {'x': 2} }}"), "True");
    assert_eq!(render("{{ {'x': 1, 'x': 2} == {'x': 1, 'x': 2} }}"), "True");
    let deep = "{ 'a': ".repeat(32) + "1" + &" }".repeat(32);
    assert_eq!(render(&format!("{{{{ {deep} == {deep} }}}}")), "True");
    assert_eq!(render("{{ strftime_now }}"), "<object>");
    assert_eq!(render("{{ [strftime_now] }}"), "[<object>]");
}

#[test]
fn int_filter_handles_whitespace_decimals_floats_defaults_and_bases() {
    let context = json!({
        "padded": " 12 ",
        "dec": "-3.7",
        "bad": "abc",
        "hex": " 0x10 ",
        "neg_hex": "-0x10",
        "flt": 3.9,
        "neg_flt": -3.9,
        "min_i64": "-9223372036854775808",
        "overflow_f": 1.0e20,
    });
    let render = |expr: &str| {
        CompiledTemplate::compile(&format!("{{{{ {expr} }}}}"))
            .unwrap()
            .render(context.as_object().unwrap(), &[])
            .unwrap()
            .text
    };
    assert_eq!(render("padded|int"), "12");
    assert_eq!(render("dec|int"), "-3");
    assert_eq!(render("flt|int"), "3");
    assert_eq!(render("neg_flt|int"), "-3");
    assert_eq!(render("bad|int"), "0");
    assert_eq!(render("bad|int(42)"), "42");
    assert_eq!(render("bad|int(default=42)"), "42");
    assert_eq!(render("bad|int(default=none)"), "None");
    assert_eq!(render("bad|int(default=none) is none"), "True");
    assert_eq!(render("bad|int(default='n/a')"), "n/a");
    assert_eq!(render("bad|int(2.5)"), "2.5");
    assert_eq!(render("bad|int(strftime_now)"), "<object>");
    assert_eq!(render("flt|int(0, 16)"), "3");
    assert_eq!(render("hex|int(0, 16)"), "16");
    assert_eq!(render("hex|int(base=16)"), "16");
    assert_eq!(render("neg_hex|int(base=16)"), "-16");
    assert_eq!(render("'0b1'|int(0, 16)"), "177");
    assert_eq!(render("'0X10'|int(base=16)"), "16");
    assert_eq!(render("'0B1010'|int(0, 2)"), "10");
    assert_eq!(render("'0O17'|int(base=8)"), "15");
    assert_eq!(render("'0x1'|int(0, 36)"), "1189");
    assert_eq!(render("'0x'|int(7, 16)"), "7");
    assert_eq!(render("'0b1010'|int(0, 2)"), "10");
    assert_eq!(render("'0o17'|int(base=8)"), "15");
    assert_eq!(render("'0x10'|int(base=0)"), "16");
    assert_eq!(render("min_i64|int"), "-9223372036854775808");
    assert_eq!(render("'-9223372036854775809'|int(7)"), "7");
    assert_eq!(render("'9223372036854775808'|int(7)"), "7");
    assert_eq!(render("'-+5'|int(7)"), "7");
    assert_eq!(render("'0x+5'|int(7, 16)"), "7");
    assert_eq!(render("overflow_f|int(99)"), "99");
    assert_eq!(render("'bad'|int(7, 99)"), "7");
    assert_eq!(render("'bad'|int(7, -1)"), "7");
    assert_eq!(render("'bad'|int(7, 1)"), "7");
}

#[test]
fn sort_and_dictsort_use_total_order_on_mixed_numeric_and_string_json() {
    // Previously `10 < "2" < 3 < 10` formed a comparison cycle and panicked `driftsort`
    // on slices large enough to enter partitioning.
    let mut mixed = Vec::new();
    let mut objects = Vec::new();
    let mut map = serde_json::Map::new();
    let cycle = [
        json!(10),
        json!("2"),
        json!(3),
        json!(true),
        json!("10"),
        json!(-5),
        json!(2.5),
        json!("b"),
        json!("A"),
        json!(null),
    ];
    for round in 0..5 {
        for (i, value) in cycle.iter().enumerate() {
            mixed.push(value.clone());
            objects.push(json!({"v": value, "id": round * cycle.len() + i}));
            map.insert(format!("k{:02}", round * cycle.len() + i), value.clone());
        }
    }
    let context = json!({
        "mixed": mixed,
        "objects": objects,
        "map": map,
    });

    let rendered = CompiledTemplate::compile("{{ mixed|sort|tojson }}")
        .unwrap()
        .render(context.as_object().unwrap(), &[])
        .unwrap();
    let sorted: Vec<serde_json::Value> = serde_json::from_str(&rendered.text).unwrap();
    assert_eq!(sorted.len(), 50);
    // Numbers partition before non-numbers in numeric order (`-5 < true(1) < 2.5 < 3 < 10`),
    // followed by text-folded non-numbers (`"10" < "2" < "A" < "b" < None`).
    assert_eq!(sorted[0..5], vec![json!(-5); 5]);
    assert_eq!(sorted[5..10], vec![json!(true); 5]);
    assert_eq!(sorted[10..15], vec![json!(2.5); 5]);
    assert_eq!(sorted[15..20], vec![json!(3); 5]);
    assert_eq!(sorted[20..25], vec![json!(10); 5]);
    assert_eq!(sorted[25..30], vec![json!("10"); 5]);
    assert_eq!(sorted[30..35], vec![json!("2"); 5]);
    assert_eq!(sorted[35..40], vec![json!("A"); 5]);
    assert_eq!(sorted[40..45], vec![json!("b"); 5]);
    assert_eq!(sorted[45..50], vec![json!(null); 5]);

    let reversed = CompiledTemplate::compile("{{ mixed|sort(reverse=true)|tojson }}")
        .unwrap()
        .render(context.as_object().unwrap(), &[])
        .unwrap();
    let rev_sorted: Vec<serde_json::Value> = serde_json::from_str(&reversed.text).unwrap();
    assert_eq!(rev_sorted.len(), 50);
    assert_eq!(rev_sorted[0..5], vec![json!(null); 5]);
    assert_eq!(rev_sorted[45..50], vec![json!(-5); 5]);

    let by_attr = CompiledTemplate::compile("{{ objects|sort(attribute='v',case_sensitive=true)|length }}")
        .unwrap()
        .render(context.as_object().unwrap(), &[])
        .unwrap();
    assert_eq!(by_attr.text, "50");

    let dict_sorted = CompiledTemplate::compile("{{ map|dictsort(by='value')|tojson }}")
        .unwrap()
        .render(context.as_object().unwrap(), &[])
        .unwrap();
    let pairs: Vec<(String, serde_json::Value)> = serde_json::from_str(&dict_sorted.text).unwrap();
    assert_eq!(pairs.len(), 50);
    assert!(pairs[0..5].iter().all(|(_, v)| v == &json!(-5)));
    assert!(pairs[20..25].iter().all(|(_, v)| v == &json!(10)));
    assert!(pairs[45..50].iter().all(|(_, v)| v.is_null()));

    let dict_rev = CompiledTemplate::compile("{{ map|dictsort(by='value',reverse=true)|tojson }}")
        .unwrap()
        .render(context.as_object().unwrap(), &[])
        .unwrap();
    let rev_pairs: Vec<(String, serde_json::Value)> = serde_json::from_str(&dict_rev.text).unwrap();
    assert_eq!(rev_pairs.len(), 50);
    assert!(rev_pairs[0..5].iter().all(|(_, v)| v.is_null()));
    assert!(rev_pairs[45..50].iter().all(|(_, v)| v == &json!(-5)));
}

#[test]
fn replace_preserves_ordinary_spans_and_hints() {
    let context = json!({
        "user": "hello foo world",
        "from_arg": "foo",
        "to_arg": "BAR",
    });
    let render = |src: &str, ctx: &serde_json::Value, hints: &[(usize, usize)]| {
        CompiledTemplate::compile(src)
            .unwrap()
            .render(ctx.as_object().unwrap(), hints)
            .unwrap()
    };

    // 1. Non-empty matches in both filter and method forms keep untouched template controls
    //    non-ordinary while keeping ordinary request text and affected replacements ordinary.
    for expr in [
        "{{ ('<|patch|>' + user + '<|end|>') | replace('foo', 'barbaz') }}",
        "{{ ('<|patch|>' + user + '<|end|>').replace('foo', 'barbaz') }}",
    ] {
        let rendered = render(expr, &context, &[]);
        assert_eq!(rendered.text, "<|patch|>hello barbaz world<|end|>");
        let patch_end = "<|patch|>".len();
        let end_start = rendered.text.find("<|end|>").unwrap();
        assert!(!crate::frontend::overlaps_ordinary(&rendered.ordinary, 0, patch_end), "{expr}: {rendered:?}");
        assert!(crate::frontend::within_ordinary(&rendered.ordinary, patch_end, end_start), "{expr}: {rendered:?}");
        assert!(!crate::frontend::overlaps_ordinary(&rendered.ordinary, end_start, rendered.text.len()), "{expr}: {rendered:?}");
    }

    // 2. Non-ordinary match with ordinary `to` marks only the inserted `to` ordinary while
    //    keeping surrounding template controls non-ordinary.
    let ordinary_to = render(
        "{{ ('<|a|>TAG<|b|>') | replace('TAG', to_arg) }}",
        &context,
        &[],
    );
    assert_eq!(ordinary_to.text, "<|a|>BAR<|b|>");
    let bar_start = ordinary_to.text.find("BAR").unwrap();
    assert!(!crate::frontend::overlaps_ordinary(&ordinary_to.ordinary, 0, bar_start));
    assert!(crate::frontend::within_ordinary(&ordinary_to.ordinary, bar_start, bar_start + 3));
    assert!(!crate::frontend::overlaps_ordinary(&ordinary_to.ordinary, bar_start + 3, ordinary_to.text.len()));

    // 3. Ordinary `from` falls back conservatively to marking the entire result ordinary.
    for expr in [
        "{{ ('<|patch|>' + user) | replace(from_arg, 'X') }}",
        "{{ ('<|patch|>' + user).replace(from_arg, 'X') }}",
    ] {
        let rendered = render(expr, &context, &[]);
        assert_eq!(rendered.text, "<|patch|>hello X world");
        assert!(crate::frontend::within_ordinary(&rendered.ordinary, 0, rendered.text.len()), "{expr}: {rendered:?}");
    }

    // 4. `count = 0` is a no-op and preserves exact spans; `count = 1` replaces only the first match.
    let count_zero = render(
        "{{ ('<|p|>' + user) | replace('o', '0', 0) }}",
        &context,
        &[],
    );
    assert_eq!(count_zero.text, "<|p|>hello foo world");
    assert!(!crate::frontend::overlaps_ordinary(&count_zero.ordinary, 0, 5));
    assert!(crate::frontend::within_ordinary(&count_zero.ordinary, 5, count_zero.text.len()));

    let count_one = render(
        "{{ ('<|p|>' + user + '<|q|>') | replace('o', 'OO', 1) }}",
        &context,
        &[],
    );
    assert_eq!(count_one.text, "<|p|>hellOO foo world<|q|>");
    let q_start = count_one.text.find("<|q|>").unwrap();
    assert!(!crate::frontend::overlaps_ordinary(&count_one.ordinary, 0, 5));
    assert!(crate::frontend::within_ordinary(&count_one.ordinary, 5, q_start));
    assert!(!crate::frontend::overlaps_ordinary(&count_one.ordinary, q_start, count_one.text.len()));

    // 5. Empty `from` (`from == ""`) marks insertions touching ordinary boundaries ordinary while
    //    keeping purely template-internal insertions non-ordinary.
    let empty_from = render(
        "{{ ('<A>' + 'hi' + '<B>') | replace('', '|') }}",
        &json!({}),
        &[],
    );
    assert!(empty_from.ordinary.is_empty());

    let empty_from_mixed = render(
        "{{ ('AB' + u + 'CD') | replace('', '.') }}",
        &json!({"u": "xy"}),
        &[],
    );
    // Input bytes: "AB" (0..2, non-ordinary), "xy" (2..4, ordinary), "CD" (4..6, non-ordinary).
    // Result: ".A.B.x.y.C.D." — dots at boundaries 2, 3, 4 touch ordinary "xy"; dots at 0, 1, 5, 6 do not.
    assert_eq!(empty_from_mixed.text, ".A.B.x.y.C.D.");
    assert!(!crate::frontend::overlaps_ordinary(&empty_from_mixed.ordinary, 0, 4)); // ".A.B"
    assert!(crate::frontend::within_ordinary(&empty_from_mixed.ordinary, 4, 9)); // ".x.y."
    assert!(!crate::frontend::overlaps_ordinary(&empty_from_mixed.ordinary, 9, empty_from_mixed.text.len())); // "C.D."

    // 6. Shifted checkpoint hints survive non-empty `replace` over hinted message content.
    let hinted_ctx = json!({"messages": [{"content": "ab foo cd"}, {"content": "ef"}]});
    let hinted = render(
        "{{ ('<|s|>' + messages[0].content + '<|m|>' + messages[1].content) | replace('foo', 'foobar') }}",
        &hinted_ctx,
        &[(0, 1)],
    );
    assert_eq!(hinted.text, "<|s|>ab foobar cd<|m|>ef");
    let expected_hint_pos = "<|s|>ab foobar cd".len();
    assert!(
        hinted
            .marks
            .iter()
            .any(|m| matches!(m, Mark::Hint(pos) if *pos == expected_hint_pos)),
        "expected shifted hint at {expected_hint_pos}, got {:?}",
        hinted.marks
    );

    // 7. Cross-boundary matches spanning template and ordinary text mark the replacement
    //    ordinary while preserving untouched template controls.
    let left_cross = render(
        "{{ ('<|p|><|a|>' + user + '<|end|>') | replace('a|>hello', '<|c|>') }}",
        &context,
        &[],
    );
    assert_eq!(left_cross.text, "<|p|><|<|c|> foo world<|end|>");
    let c_start = left_cross.text.find("<|c|>").unwrap();
    let end_start = left_cross.text.find("<|end|>").unwrap();
    assert!(!crate::frontend::overlaps_ordinary(&left_cross.ordinary, 0, c_start));
    assert!(crate::frontend::within_ordinary(&left_cross.ordinary, c_start, end_start));
    assert!(!crate::frontend::overlaps_ordinary(&left_cross.ordinary, end_start, left_cross.text.len()));

    let right_cross = render(
        "{{ ('<|p|>' + user + '<|b|><|end|>') | replace('world<|b', '<|c|>') }}",
        &context,
        &[],
    );
    assert_eq!(right_cross.text, "<|p|>hello foo <|c|>|><|end|>");
    let p_end = "<|p|>".len();
    let tail_start = right_cross.text.find("|><|end|>").unwrap();
    assert!(!crate::frontend::overlaps_ordinary(&right_cross.ordinary, 0, p_end));
    assert!(crate::frontend::within_ordinary(&right_cross.ordinary, p_end, tail_start));
    assert!(!crate::frontend::overlaps_ordinary(&right_cross.ordinary, tail_start, right_cross.text.len()));

    // 8. Empty `from` (`from == ""`) with an ordinary `to` marks every inserted `to` ordinary
    //    while keeping untouched template characters non-ordinary.
    let empty_ordinary_to_pure = render(
        "{{ 'AB' | replace('', to_arg) }}",
        &context,
        &[],
    );
    assert_eq!(empty_ordinary_to_pure.text, "BARABARBBAR");
    assert_eq!(empty_ordinary_to_pure.ordinary, vec![0..3, 4..7, 8..11]);

    let empty_ordinary_to_mixed = render(
        "{{ ('AB' + u + 'CD') | replace('', to_arg) }}",
        &json!({"u": "xy", "to_arg": "BAR"}),
        &[],
    );
    // "BAR" + "A" + "BAR" + "B" + "BARxBARyBAR" + "C" + "BAR" + "D" + "BAR"
    assert_eq!(empty_ordinary_to_mixed.text, "BARABARBBARxBARyBARCBARDBAR");
    assert_eq!(
        empty_ordinary_to_mixed.ordinary,
        vec![0..3, 4..7, 8..19, 20..23, 24..27]
    );

    // 9. Deletion (`to == ""`) coalesces adjacent ordinary spans cleanly, and mixed-provenance
    //    `to` preserves template vs ordinary parts on non-ordinary matches.
    let deleted = render(
        "{{ ('<|p|>' + u1 + 'SEP' + u2 + '<|q|>') | replace('SEP', '') }}",
        &json!({"u1": "foo", "u2": "bar"}),
        &[],
    );
    assert_eq!(deleted.text, "<|p|>foobar<|q|>");
    assert_eq!(deleted.ordinary, vec![5..11]);

    let mixed_to = render(
        "{{ '<|a|>TAG<|b|>' | replace('TAG', '<|t|>' + to_arg + '</|t|>') }}",
        &context,
        &[],
    );
    assert_eq!(mixed_to.text, "<|a|><|t|>BAR</|t|><|b|>");
    let bar_start = mixed_to.text.find("BAR").unwrap();
    assert_eq!(mixed_to.ordinary, vec![bar_start..bar_start + 3]);
}
