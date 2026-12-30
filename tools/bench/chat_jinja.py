# /// script
# requires-python = ">=3.10"
# dependencies = ["transformers==5.18.0", "jinja2==3.1.6"]
# ///
"""tools/bench/chat_jinja.py: jinja semantics cases for libtoks_chat, rendered by transformers 5.18's own jinja
environment (the one apply_chat_template uses), so toks is held to jinja2 itself on the corners real templates
reach only now and then.

    uv run tools/bench/chat_jinja.py [--out build/chat/jinja] [--fuzz 3000] [--seed 1]
    python3 tools/bench/chat_jinja.py ... then: python3 tools/bench/chat_parity.py build/chat/jinja

Two parts:
  h_<name>/  hand-written cases: lexer and whitespace control, literals, python's number and repr formatting,
             operators, every filter and test toks implements, python str / dict / list methods, slicing, loops
             and scoping, macros, set, namespace, undefined, strftime_now, tojson.
  f_<n>/     a differential fuzzer: random expressions over a fixed set of values (ints, floats, strings with
             unicode, lists, dicts, none, undefined), as {{ e }}, {% if e %} and {% for x in e %}.
Each case is a directory in chat_parity.py's layout: template.jinja, t.in.json ({"vars", "now"}), t.txt or t.err.
A case jinja2 refuses must be refused by toks too; a case toks refuses as unsupported shows as unsup."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from chat_ref import NOW, freeze_clock  # noqa: E402

V = {
    "i": 7, "z": 0, "neg": -3, "big": 12345678901234, "f": 2.5, "g": 0.1, "h": 1.0, "e": 1e-07, "fz": -0.0,
    "huge": 1e20, "s": "Hello, World", "es": "", "sp": "  a b\tc \n", "u": "naïve café 東京 🤖", "ss": "straße",
    "nl": "a\nb\r\nc\n", "num": "42", "csv": "a,b,,c", "q": "it's \"quoted\" \\ back",
    "l": [3, 1, 2], "el": [], "ls": ["b", "A", "a", "C"], "mix": [1, "a", None, True, 2.5],
    "ld": [{"n": "x", "v": 2, "t": {"k": 1}}, {"n": "Y", "v": 1, "t": {"k": 3}}, {"n": "x", "v": 3}],
    "d": {"b": 1, "a": 2, "c": None}, "ed": {}, "nd": {"x": {"y": [1, {"z": "deep"}]}},
    "n": None, "t": True, "fa": False, "bigj": 123456789012345678901234567890,
    "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"},
                 {"role": "assistant", "content": "yo", "tool_calls": [{"function": {"name": "f",
                                                                         "arguments": {"a": 1, "b": "x"}}}]},
                 {"role": "user", "content": [{"type": "text", "text": "part"}]}],
}

HAND = {
    # lexer and whitespace control (trim_blocks, lstrip_blocks on)
    "ws_trim": "{% if true %}\nA\n{% endif %}\nB\n",
    "ws_lstrip": "  {% if true %}\n  X\n  {% endif %}\nY",
    "ws_lstrip_mid": "a  {% if true %}b{% endif %}  c",
    "ws_minus": "a  \n {{- 'x' -}} \n  b {%- if true -%}  c  {%- endif -%}  d",
    "ws_plus": "  {%+ if true %}x{% endif +%}\ny",
    "ws_comment": "a\n  {# c #}\nb {#- c -#} c\n{# multi\nline #}d",
    "ws_unicode_minus": "a 　 {{- 'x' -}}   b",
    "ws_crlf": "a\r\n{% if true %}\r\nb\r\n{% endif %}\r\nc\r\n",
    "ws_trailing_nl": "x\n\n",
    "ws_raw": "{% raw %}{{ not }} {% evaluated %}{% endraw %}\n{%- raw -%}  r  {%- endraw %}",
    "ws_tab_lstrip": "\t{% if true %}t{% endif %}",
    "ws_expr_no_trim": "{{ 'a' }}\nb",
    "ws_set_block": "{% set x %}\n  v\n{% endset %}[{{ x }}]",
    # literals and output formatting
    "lit_str_escapes": "{{ 'a\\nb' }}|{{ \"\\u00e9\\x41\\t\" }}|{{ 'it\\'s' }}|{{ \"a\" 'b' }}|{{ '\\\\' }}",
    "lit_numbers": "{{ 1_000 }} {{ 1.5e3 }} {{ 0.1 + 0.2 }} {{ 1e16 }} {{ 1e15 }} {{ 1e-5 }} {{ 0.0001 }} {{ -0.0 }}",
    "lit_floats_repr": "{{ 1/3 }} {{ 2/2 }} {{ 1e300*10 }} {{ 123456789.123456789 }} {{ 5e-324 }} {{ 1.5e-10 }}",
    "lit_containers": "{{ [1,'a',none,true,2.5,[]] }} {{ {'a':1,'b':'x'} }} {{ (1,) }} {{ () }} {{ (1,2) }}",
    "lit_consts": "{{ true }} {{ True }} {{ false }} {{ none }} {{ None }} [{{ x }}]",
    "lit_nested_repr": "{{ ['it\\'s', \"q\\\"\", 'both\\'\"', '\\n\\t\\\\', 'é', '\\x01', '\\u2028'] }}",
    "lit_dict_repr": "{{ {'k': {'n': none, 'l': [1.0, -0.0]}, 1: 'int key'} }}",
    # arithmetic
    "op_div": "{{ 7/2 }} {{ 7//2 }} {{ -7//2 }} {{ 7%3 }} {{ -7%3 }} {{ 7%-3 }} {{ 7.5//2 }} {{ -7.5%2 }}",
    "op_pow": "{{ 2**10 }} {{ 2**-1 }} {{ -2**2 }} {{ 2**3**2 }} {{ 2.0**0.5 }}",
    "op_concat": "{{ 'a' ~ 1 ~ none ~ true ~ 2.0 ~ [1] }}",
    "op_str_add": "{{ 'a' + 'b' }} {{ [1] + [2] }} {{ 'ab' * 3 }} {{ [0] * 3 }} {{ 3 * 'x' }}",
    "op_str_add_int": "{{ 'a' + 1 }}",
    "op_div_zero": "{{ 1/0 }}",
    "op_mod_zero": "{{ 1%0 }}",
    "op_bool_ops": "{{ true and 'a' or 'b' }} {{ none or 0 or '' or [] or 'last' }} {{ 0 and 1 }} {{ not 0 }}",
    "op_cmp": "{{ 1 == 1.0 }} {{ 'a' < 'b' }} {{ [1,2] < [1,3] }} {{ none == none }} {{ 1 < 2 < 3 }} {{ 3 > 2 > 2 }}",
    "op_cmp_bad": "{{ 1 < 'a' }}",
    "op_in": "{{ 'a' in 'cat' }} {{ 1 in [1] }} {{ 'k' in {'k':1} }} {{ 2 not in [1] }} {{ '' in 'x' }}",
    "op_neg": "{{ -f }} {{ -(neg) }} {{ +3 }} {{ -fz }}",
    "op_cond": "{{ 'a' if t else 'b' }}[{{ 'a' if fa }}]{{ 'x' if n is none else 'y' }}",
    "op_prec": "{{ not 1 == 2 }} {{ 1 + 2 * 3 }} {{ (1 + 2) * 3 }} {{ 2 * 3 ~ 4 }} {{ 1 ~ 2 + 3 }}",
    "op_bigint": "{{ big * 1000 }} {{ big ** 2 }}",
    "op_int_overflow": "{{ 2**64 }}",
    "op_str_mod": "{{ '%s-%d' % ('a', 3) }}",
    # filters
    "f_round": "{{ 2.5|round }} {{ 3.5|round }} {{ 1.25|round(1) }} {{ 2.7|round(0,'floor') }} {{ 2.1|round(0,'ceil') }} {{ 7|round }} {{ (-2.5)|round }}",
    "f_int_float": "{{ '42'|int }} {{ '4.7'|int }} {{ 'x'|int }} {{ 'x'|int(5) }} {{ 3.9|int }} {{ '3.5'|float }} {{ 'x'|float }} {{ true|int }} {{ '0x1A'|int(0,16) }} {{ ' 7 '|int }}",
    "f_abs": "{{ -3|abs }} {{ (-3)|abs }} {{ -2.5|abs }}",
    "f_case": "{{ s|upper }} {{ s|lower }} {{ 'hello-world it\\'s'|title }} {{ 'hELLO wORLD'|capitalize }} {{ 'a b'|title }}",
    "f_case_unicode": "{{ u|upper }} {{ ss|upper }} {{ 'ÉCOLE'|lower }}",
    "f_first_last": "{{ l|first }} {{ l|last }} {{ s|first }} [{{ el|first }}] {{ 'x'|last }}",
    "f_length": "{{ s|length }} {{ u|length }} {{ d|length }} {{ el|count }} {{ ''|length }}",
    "f_join": "{{ l|join }} {{ l|join(', ') }} {{ ld|join('|', attribute='n') }} {{ d|join('-') }} {{ 'abc'|join('.') }}",
    "f_list": "{{ 'abc'|list }} {{ d|list }} {{ range(3)|list }}",
    "f_default": "{{ x|default('d') }} {{ n|default('d') }} {{ n|default('d', true) }} {{ ''|d('e', true) }} {{ 0|default(1) }}",
    "f_sort": "{{ ls|sort }} {{ ls|sort(case_sensitive=true) }} {{ l|sort(reverse=true) }} {{ ld|sort(attribute='v')|map(attribute='n')|list }} {{ ld|sort(attribute='n,v')|map(attribute='v')|list }}",
    "f_dictsort": "{{ d|dictsort }} {{ {'B':1,'a':2}|dictsort }} {{ {'B':1,'a':2}|dictsort(true) }} {{ {'x':2,'y':1}|dictsort(by='value') }} {{ d|dictsort(reverse=true) }}",
    "f_unique": "{{ ['a','A','b','a']|unique|list }} {{ ['a','A']|unique(case_sensitive=true)|list }} {{ ld|unique(attribute='n')|map(attribute='v')|list }}",
    "f_minmax": "{{ l|max }} {{ l|min }} {{ ls|max }} {{ ls|min }} {{ ld|max(attribute='v') }} [{{ el|max }}]",
    "f_sum": "{{ l|sum }} {{ l|sum(start=10) }} {{ ld|sum(attribute='v') }} {{ [0.1,0.2]|sum }}",
    "f_map": "{{ ls|map('upper')|list }} {{ ld|map(attribute='t.k')|list }} {{ ld|map(attribute='t.k', default=0)|list }} {{ l|map('string')|join }}",
    "f_select": "{{ l|select('odd')|list }} {{ l|reject('odd')|list }} {{ mix|select|list }} {{ l|select('gt', 1)|list }} {{ l|select('in', [1,3])|list }}",
    "f_selectattr": "{{ ld|selectattr('n','equalto','x')|map(attribute='v')|list }} {{ ld|rejectattr('t')|list }} {{ messages|selectattr('role','eq','user')|list|length }} {{ ld|selectattr('t.k','gt',1)|list|length }}",
    "f_replace": "{{ s|replace('l','L') }} {{ s|replace('l','L',2) }} {{ 'aaa'|replace('','-') }}",
    "f_reverse": "{{ s|reverse }} {{ l|reverse|list }} {{ u|reverse }}",
    "f_string": "{{ l|string }} {{ n|string }} {{ 1.0|string }} {{ d|string }} {{ 'x'|string }}",
    "f_trim": "[{{ sp|trim }}] [{{ 'xxaxx'|trim('x') }}] [{{ ' a　'|trim }}]",
    "f_indent": "{{ nl|indent }}|{{ nl|indent(2, true) }}|{{ 'a\\n\\nb'|indent(2, blank=true) }}|{{ 'a\\nb'|indent('> ') }}",
    "f_wordcount": "{{ s|wordcount }} {{ u|wordcount }} {{ ''|wordcount }} {{ 'a-b c_d'|wordcount }}",
    "f_tojson": "{{ d|tojson }} {{ u|tojson }} {{ q|tojson }} {{ [1.0, 1e20, 1e-7, -0.0, big]|tojson }} {{ n|tojson }} {{ 'a</b>&\\''|tojson }}",
    "f_tojson_args": "{{ nd|tojson(indent=2) }}\n{{ d|tojson(sort_keys=true) }}\n{{ d|tojson(separators=(',', ':')) }}\n{{ u|tojson(ensure_ascii=true) }}\n{{ l|tojson(indent='\\t') }}\n{{ ed|tojson(indent=2) }} {{ el|tojson(indent=2) }}",
    "f_items": "{{ d|items|list }} {% for k, v in d|items %}{{ k }}={{ v }};{% endfor %}",
    "f_escape": "{{ '<a href=\"x\">&\\''|e }} {{ '<b>'|safe }} {{ '<b>'|escape|length }}",
    "f_count": "{{ 'banana'|count }}",
    "f_filter_block": "{% filter upper %}a{{ 'b' }}c{% endfilter %}",
    "f_unknown_unreached": "{% if false %}{{ x|from_json }}{% endif %}ok",
    "f_unknown_reached": "{{ x|from_json }}",
    "f_chain": "{{ messages|map(attribute='role')|unique|list|join(',')|upper }}",
    # tests
    "t_all": "{% for v in [0, 1, 2.5, 'a', '', none, true, false, [], {}, [1], {'a':1}] %}"
             "{{ v is defined }}{{ v is none }}{{ v is string }}{{ v is number }}{{ v is integer }}{{ v is float }}"
             "{{ v is mapping }}{{ v is iterable }}{{ v is sequence }}{{ v is boolean }}{{ v is true }}{{ v is false }}"
             "{{ v is callable }};{% endfor %}",
    "t_cmp": "{{ 3 is divisibleby 3 }} {{ 3 is odd }} {{ 4 is even }} {{ 2 is eq 2 }} {{ 2 is equalto 2.0 }} {{ 2 is ne 3 }} {{ 2 is lt 3 }} {{ 2 is le 2 }} {{ 3 is gt 2 }} {{ 3 is ge 4 }} {{ 1 is in [1] }} {{ 'abc' is lower }} {{ 'ABC' is upper }} {{ none is sameas none }} {{ 1 is sameas true }}",
    "t_undef": "{{ x is defined }} {{ x is undefined }} {{ x is none }} {{ d.zz is defined }} {{ l[9] is defined }} {{ n.y is defined }}",
    "t_not": "{{ x is not defined }} {{ 3 is not odd }} {{ not x is defined }}",
    # attribute / item access, undefined
    "a_access": "{{ d.a }} {{ d['b'] }} {{ nd.x.y[1].z }} {{ nd['x']['y'][0] }} {{ l[0] }} {{ l[-1] }} [{{ l[9] }}] [{{ d.zz }}] {{ s[0] }} {{ messages[1].content }}",
    "a_undef_attr_on_undef": "{{ x.y }}",
    "a_undef_attr_on_none": "{{ n.y }}",
    "a_undef_item_chain": "{{ d.zz.y }}",
    "a_undef_print_ok": "[{{ x }}][{{ d.zz }}][{{ x|default('') }}][{{ x is defined and x.y }}]",
    "a_undef_iter": "{% for i in x %}{{ i }}{% else %}empty{% endfor %} {{ x|length }} {{ x|list }}",
    "a_undef_ops": "{{ x ~ 'a' }} {{ not x }} {{ x == none }} {{ 'a' if x else 'b' }}",
    "a_undef_add": "{{ x + 1 }}",
    "a_iter_none": "{% for i in n %}{% endfor %}",
    "a_slicing": "{{ s[1:] }} {{ s[::-1] }} {{ s[1:5:2] }} {{ l[:-1] }} {{ l[::2] }} {{ u[2:6] }} {{ s[-3:] }} {{ l[5:] }} {{ s[:100] }}",
    "a_dict_methods": "{{ d.get('a') }} {{ d.get('zz') }} {{ d.get('zz', 9) }} {{ d.keys()|list }} {{ d.values()|list }} {{ d.items()|list }} {{ d.copy() }}",
    "a_dict_mutate": "{% set _ = d.update({'q': 1}) %}",
    "a_list_mutate": "{% set _ = l.append(1) %}",
    "a_list_methods": "{{ l.index(1) }} {{ l.count(3) }} {{ [1,1].count(1) }}",
    "a_dict_iter_order": "{% for k in d %}{{ k }}{% endfor %} {% for k, v in d.items() %}{{ k }}{{ v }}{% endfor %}",
    "a_dict_keys_mixed": "{{ {1: 'a', '1': 'b', true: 'c'} }}",
    # str methods
    "m_strip": "[{{ sp.strip() }}][{{ sp.lstrip() }}][{{ sp.rstrip() }}][{{ 'xxaxx'.strip('x') }}][{{ ' a　'.strip() }}]",
    "m_split": "{{ csv.split(',') }} {{ sp.split() }} {{ csv.split(',', 1) }} {{ csv.rsplit(',', 1) }} {{ 'a  b'.split(' ') }} {{ ''.split() }} {{ ''.split(',') }} {{ sp.split(none, 1) }}",
    "m_startswith": "{{ s.startswith('He') }} {{ s.startswith(('x','H')) }} {{ s.endswith('ld') }} {{ s.startswith('e', 1) }} {{ s.endswith(('a','d')) }}",
    "m_find": "{{ s.find('o') }} {{ s.rfind('o') }} {{ s.find('o', 5) }} {{ s.find('zz') }} {{ s.index('W') }} {{ s.count('l') }} {{ u.find('東') }}",
    "m_index_missing": "{{ s.index('zz') }}",
    "m_replace": "{{ s.replace('l', 'L') }} {{ s.replace('l', 'L', 1) }}",
    "m_case": "{{ s.upper() }} {{ s.lower() }} {{ 'hello world'.title() }} {{ 'hELLO'.capitalize() }} {{ s.swapcase() if false else 1 }}",
    "m_is": "{{ num.isdigit() }} {{ s.isalpha() }} {{ 'abc'.isalpha() }} {{ ' '.isspace() }} {{ 'ab1'.isalnum() }} {{ 'abc'.islower() }} {{ 'ABC'.isupper() }} {{ ''.isdigit() }}",
    "m_join": "{{ ', '.join(ls) }} {{ ''.join(['a','b']) }}",
    "m_splitlines": "{{ nl.splitlines() }}",
    "m_format": "{{ '{}-{}'.format(1, 'a') }} {{ '{0}{0}'.format('x') }} {{ '{n}!'.format(n=3) }} {{ '{{}}{}'.format(1) }}",
    "m_on_none": "{{ n.strip() }}",
    # loops and scoping
    "l_loopvars": "{% for i in l %}{{ loop.index }}{{ loop.index0 }}{{ loop.revindex }}{{ loop.revindex0 }}{{ loop.first }}{{ loop.last }}{{ loop.length }};{% endfor %}",
    "l_prevnext": "{% for i in l %}[{{ loop.previtem }}|{{ loop.nextitem }}]{% endfor %}",
    "l_cycle_changed": "{% for i in [1,1,2,2,1] %}{{ loop.cycle('a','b','c') }}{{ loop.changed(i) }};{% endfor %}",
    "l_filter": "{% for i in l if i > 1 %}{{ loop.index }}:{{ i }}{{ loop.last }};{% endfor %}",
    "l_else": "{% for i in el %}x{% else %}empty{% endfor %}{% for i in l if i > 9 %}x{% else %}none{% endfor %}",
    "l_break": "{% for i in range(10) %}{% if i == 3 %}{% break %}{% endif %}{% if i == 1 %}{% continue %}{% endif %}{{ i }}{% endfor %}",
    "l_unpack": "{% for a, b in [[1,2],(3,4)] %}{{ a }}{{ b }};{% endfor %}{% for k, v in d.items() %}{{ k }};{% endfor %}",
    "l_unpack_bad": "{% for a, b in [[1,2,3]] %}{% endfor %}",
    "l_str_iter": "{% for c in u %}[{{ c }}]{% endfor %}",
    "l_dict_iter": "{% for k in nd %}{{ k }}{% endfor %}",
    "l_set_scope": "{% set x = 1 %}{% for i in l %}{% set x = i %}{{ x }}{% endfor %}={{ x }}",
    "l_set_if_scope": "{% set x = 1 %}{% if true %}{% set x = 2 %}{% endif %}{{ x }}",
    "l_ns": "{% set ns = namespace(c=0, s='') %}{% for i in l %}{% set ns.c = ns.c + i %}{% set ns.s = ns.s ~ i %}{% endfor %}{{ ns.c }} {{ ns.s }} {{ ns.zz is defined }}",
    "l_nested_loop": "{% for a in [1,2] %}{% set outer = loop %}{% for b in [3,4] %}{{ outer.index }}{{ loop.index }}{{ a }}{{ b }};{% endfor %}{% endfor %}",
    "l_loop_outside": "{{ loop is defined }}",
    "l_range": "{{ range(5)|list }} {{ range(1,10,3)|list }} {{ range(-1)|list }} {{ range(10,0,-3)|list }} {{ range(3)|length }}",
    "l_recursive": "{% for i in [[1,[2]],3] recursive %}{% if i is iterable %}({{ loop(i) }}){% else %}{{ i }}{% endif %}{% endfor %}",
    "l_messages": "{% for m in messages %}{{ m.role }}:{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}{% if m.tool_calls %}{% for tc in m.tool_calls %}{{ tc.function.arguments|tojson }}{% endfor %}{% endif %}\n{% endfor %}",
    # macros
    "mac_basic": "{% macro f(a, b='B', c=none) %}[{{ a }}{{ b }}{{ c }}]{% endmacro %}{{ f(1) }}{{ f(1, 2) }}{{ f(1, c=3) }}{{ f(a=0) }}",
    "mac_global": "{% macro f() %}{{ g }}{% endmacro %}{% set g = 5 %}{{ f() }}",
    "mac_loopvar": "{% macro f() %}[{{ i }}]{% endmacro %}{% for i in l %}{{ f() }}{% endfor %}",
    "mac_recursion": "{% macro r(n) %}{% if n > 0 %}{{ n }}{{ r(n - 1) }}{% endif %}{% endmacro %}{{ r(4) }}",
    "mac_returns_str": "{% macro f() %}  x  {% endmacro %}[{{ f()|trim }}]{{ f()|length }}",
    "mac_too_many": "{% macro f(a) %}{% endmacro %}{{ f(1, 2) }}",
    "mac_kwargs_varargs": "{% macro f(a) %}{{ varargs }}{{ kwargs }}{% endmacro %}{{ f(1, 2, 3, k=4) }}",
    "mac_set_inside": "{% set x = 1 %}{% macro f() %}{% set x = 2 %}{{ x }}{% endmacro %}{{ f() }}{{ x }}",
    "mac_caller": "{% macro w() %}<{{ caller() }}>{% endmacro %}{% call w() %}in{% endcall %}",
    # set
    "set_tuple": "{% set a, b = 1, 2 %}{{ a }}{{ b }}{% set c, d = [3, 4] %}{{ c }}{{ d }}",
    "set_block_filter": "{% set x | upper %}abc{% endset %}{{ x }}",
    "set_dict_literal": "{% set m = {'a': [1, 2], 'b': none} %}{{ m.a[1] }}{{ m.b }}",
    # globals
    "g_raise": "{{ raise_exception('bad input: ' ~ 3) }}",
    "g_raise_cond": "{% if false %}{{ raise_exception('no') }}{% endif %}fine",
    "g_strftime": "{{ strftime_now('%Y-%m-%d %H:%M:%S') }} {{ strftime_now('%d %b %Y') }} {{ strftime_now('%A %B %j %p %y %%') }} {{ strftime_now('%I %a %w %U') }}",
    "g_dict": "{{ dict(a=1, b=2) }} {{ dict([('x', 1)]) }} {{ dict() }}",
    "g_namespace_init": "{% set ns = namespace({'a': 1}, b=2) %}{{ ns.a }}{{ ns.b }}",
    "g_special_tokens": "{{ bos_token }}{{ eos_token }}",
    "g_dict_from_keys": "{{ dict.from_keys(['a']) }}",
    # misc python reprs and coercions
    "r_bool_str": "{{ true|string }} {{ [true, false, none]|join(',') }} {{ (1 == 1)|string|lower }}",
    "r_float_ops": "{{ 3 / 1 }} {{ 2 * 0.5 }} {{ 10 / 4 }} {{ 1e16 + 1 }} {{ 0.1 * 3 }} {{ 1e-4 * 1 }} {{ 100.0 }} {{ 1e22 }}",
    "r_int_float_cmp": "{{ 1 == true }} {{ 0 == false }} {{ 1.0 in [1] }} {{ {1: 'a'}[1.0] }}",
    "r_str_cmp_unicode": "{{ 'é' > 'z' }} {{ ['é', 'z', 'E', 'e']|sort }} {{ ['é', 'z', 'E', 'e']|sort(case_sensitive=true) }}",
    "r_print_tuple_list": "{{ (1, 'a', none) }} {{ [(1, 2)] }} {{ d.items()|list|first }}",
    "r_string_concat_types": "{{ 1 ~ 1.0 ~ true ~ none ~ [none] ~ {'a': none} }}",
    # iterators: lazy, one pass, always true
    "it_truthy": "{{ 'T' if (el|select) else 'F' }} {{ 'T' if (l|reject('odd')|reject('even')) else 'F' }} {{ not (el|map('upper')) }}",
    "it_one_pass": "{% set g = l|select %}{{ g|list }}{{ g|list }}{% set r = l|reverse %}{{ r|join(',') }}|{{ r|join(',') }}",
    "it_first_consumes": "{% set g = l|map('string') %}{{ g|first }}{{ g|list }}",
    "it_in_consumes": "{% set g = l|select %}{{ 1 in g }}{{ g|list }}",
    "it_len": "{{ l|select|length }}",
    "it_last": "{{ l|select|last }}",
    "it_tojson": "{{ l|select|tojson }}",
    "it_print": "{{ l|select }}",
    "it_reverse_print": "{{ l|reverse }}",
    "it_lazy_error": "{% set g = ['a', 1]|map('upper') %}ok{{ g|first }}",
    "it_lazy_error_reached": "{{ ['a', 1]|map('abs')|list }}",
    "it_select_guard": "{{ 0|select|list }} {{ none|map('x')|list }} {{ ''|reject|list }}",
    "it_select_unknown_test": "{{ l|select('nope')|list }}",
    "it_select_unknown_test_unreached": "{% set g = l|select('nope') %}ok",
    "it_unique_unhashable": "{{ [[1], [1]]|unique|list }}",
    "it_items_lazy": "{% set g = 5|items %}ok",
    "it_items_reached": "{{ 5|items|list }}",
    "it_loop_gen": "{% for x in l|select('odd') %}{{ loop.index }}{{ x }}{{ loop.last }}{{ loop.length }};{% endfor %}",
    "it_loop_gen_break": "{% for x in [1, 'a']|map('abs') %}{{ x }}{% break %}{% endfor %}ok",
    "it_loop_peek_error": "{% for x in [1, 'a']|map('abs') %}{{ x }}{{ loop.last }}{% endfor %}",
    "it_sort_gen": "{{ l|select|sort }} {{ l|select|max }} {{ l|select|sum }} {{ l|select|join('-') }} {{ l|reverse|list }}",
    "it_reverse_gen": "{{ l|select|reverse }}",
    "it_gen_attr": "[{{ (l|select).foo }}][{{ (l|select)[0] }}][{{ (l|select) is sequence }}{{ (l|select) is iterable }}]",
    # views and ranges
    "v_items_print": "{{ d.items() }} {{ d.keys() }} {{ d.values() }} {{ ed.items() }}",
    "v_ops": "{{ d.keys()|length }} {{ 'a' in d.keys() }} {{ ('a', 2) in d.items() }} {{ 2 in d.values() }} {{ d.items()|first }} {{ d.keys() is sequence }} [{{ d.keys()[0] }}] {{ d.keys() == {'a': 0, 'b': 0, 'c': 0}.keys() }}",
    "v_tojson": "{{ d.items()|tojson }}",
    "rg_print": "{{ range(3) }} {{ range(1, 9, 2) }} {{ range(3)[1] }} {{ range(10)[2:8:2] }} {{ range(10)[::-1] }} {{ range(3)|length }} {{ 2 in range(3) }} {{ range(3) is sequence }} {{ range(0) == range(5, 5) }} {{ range(3)|reverse|list }}",
    "rg_tojson": "{{ range(3)|tojson }}",
    # macros: varargs / kwargs / caller
    "mac_varargs": "{% macro f(a) %}{{ a }}{{ varargs }}{% endmacro %}{{ f(1, 2, 3) }}{{ f(1) }}",
    "mac_kwargs": "{% macro f(a) %}{{ a }}{{ kwargs }}{% endmacro %}{{ f(1, x=2) }}",
    "mac_bad_kwarg": "{% macro f(a) %}{% endmacro %}{{ f(1, x=2) }}",
    "mac_dup_arg": "{% macro f(a) %}{% endmacro %}{{ f(1, a=2) }}",
    "mac_in_loop": "{% for i in l %}{% macro f() %}[{{ i }}]{% endmacro %}{{ f() }}{% endfor %}",
    # scoping corners
    "sc_read_then_set": "{% set x = 1 %}{% for i in [1, 2] %}{{ x }}{% set x = 2 %}{{ x }}{% endfor %}{{ x }}",
    "sc_loop_var_after": "{% for i in l %}{% endfor %}[{{ i }}]",
    "sc_ns_in_macro": "{% set ns = namespace(v=1) %}{% macro f() %}{% set ns.v = ns.v + 1 %}{% endmacro %}{{ f() }}{{ f() }}{{ ns.v }}",
    "sc_recursive": "{% for i in [[1, [2, 3]], 4] recursive %}{% if i is iterable %}<{{ loop(i) }}>{% else %}{{ i }}@{{ loop.depth }}{% endif %}{% endfor %}",
    "sc_loop_call_nonrec": "{% for i in l %}{{ loop(l) }}{% endfor %}",
    # unicode str semantics
    "u_case": "{{ 'ﬃ straße ǅ'|upper }} {{ 'ΣΑΣ ΣΑ Σ'|lower }} {{ 'ǆemal ﬁx'|title }} {{ 'ǆemal'.title() }} {{ 'éCOLE'.capitalize() }} {{ 'İ'|lower|length }}",
    "u_is": "{{ '٤٢'.isdigit() }} {{ '٤٢'.isdecimal() }} {{ '½'.isnumeric() }} {{ '½'.isdigit() }} {{ 'ǅ'.istitle() }} {{ 'Hello World'.istitle() }} {{ 'é'.isalpha() }} {{ 'Ⅻ'.isupper() }} {{ ' '.isspace() }} {{ '​'.isprintable() }} {{ ''.isprintable() }} {{ 'é'.isascii() }}",
    "u_int_parse": "{{ '٤٢'|int }} {{ '1_000'|int }} {{ '_1'|int }} {{ ' -7 '|int }} {{ '0x1f'|int(0, 16) }} {{ '1f'|int(0, 16) }} {{ '0b11'|int(0, 0) }} {{ '010'|int(0, 0) }} {{ '99999999999999999999'|int }} {{ '1e3'|int }} {{ 'inf'|int }}",
    "u_float_parse": "{{ ' 1_0.5 '|float }} {{ 'NaN'|float }} {{ '-Infinity'|float }} {{ '1e'|float }} {{ '.5'|float }} {{ '5.'|float }} {{ '٣.٥'|float }}",
    "u_repr": "{{ ['​', '­', '😀', '󠀁', '͸', '', ' '] }}",
    # numbers
    "n_round": "{{ 2.675|round(2) }} {{ 1.5|round }} {{ 0.5|round }} {{ -0.5|round }} {{ 25|round(-1) }} {{ 15|round(-1) }} {{ 7|round(1) }} {{ 1.25|round(1, 'ceil') }} {{ 1.25|round(1, 'floor') }} {{ 1e300|round(2) }}",
    "n_round_bad": "{{ 1.5|round(0, 'up') }}",
    "n_floordiv": "{{ 7.0 // 2 }} {{ -7.0 // 2 }} {{ 7 // -2.0 }} {{ 0.0 // -1 }} {{ -1e-300 % 1 }} {{ 5 % -0.0 if false else 1 }}",
    "n_big_json": "{{ bigj }} {{ bigj|tojson }} {{ bigj > 5 }} {{ bigj is integer }} {{ [bigj] }} {{ bigj|string|length }}",
    "n_huge_float": "{{ 1e308 * 10 }} {{ -(1e308 * 10) }} {{ [1e308 * 10]|tojson }}",
    "n_pct": "{{ '%s|%5s|%-5s|%.2s' % ('a', 'b', 'c', 'def') }} {{ '%d %i %05d %+d %x %X %o' % (3, 4.9, 7, 8, 255, 255, 8) }} {{ '%.3f %e %g %G' % (3.14159, 12345.678, 0.0001, 1e20) }} {{ '%(a)s-%(b)r' % {'a': 1, 'b': 'x'} }} {{ '%%' % () }} {{ '%s' % [1, 2] }} {{ '%c' % 65 }}",
    "n_pct_extra": "{{ '%s' % (1, 2) }}",
    "n_format_filter": "{{ '%s-%s'|format(1, 2) }} {{ '%(x)s'|format(x=5) }}",
    # str methods with ranges
    "s_ranges": "{{ s.find('o', 5) }} {{ s.find('o', 5, 7) }} {{ s.rfind('o', 0, 5) }} {{ s.count('l', 3) }} {{ s.startswith('llo', 2) }} {{ s.endswith('Hel', 0, 3) }} {{ s.startswith('', 50) }} {{ s.find('', 50) }} {{ u.find('café', 2) }} {{ s.count('') }}",
    "s_misc": "{{ s.removeprefix('Hello') }} {{ s.removesuffix('World') }} {{ s.partition(', ') }} {{ s.rpartition('o') }} {{ 'abc'.partition('x') }} {{ s.rindex('o') }}",
    "s_rsplit_ws": "{{ ' a b  c '.rsplit(none, 1) }} {{ ' a b  c '.rsplit(none, 0) }} {{ 'a b'.rsplit() }}",
    "s_splitlines_keep": "{{ nl.splitlines(true) }}",
    "s_replace_empty": "{{ 'abc'.replace('', '-') }} {{ 'abc'.replace('', '-', 2) }} {{ ''.replace('', 'x') }}",
    "s_unknown_method": "{{ s.zfill(20) }}",
    "s_title_filter": "{{ \"it's a-b(c)d [e]f {g}h <i>j\"|title }} {{ 'ΣΑΣ-ΣΑΣ'|title }}",
    # markup
    "mk_safe_e": "{{ '<b>'|safe|e }} {{ '<b>'|e|e }} {{ ('<b>'|safe) + '<i>' }} {{ '<i>' + ('<b>'|safe) }} {{ ('<b>'|safe) ~ '<i>' }}",
    "mk_tojson_safe": "{{ {'a': '<x>'}|tojson|safe }}",
}


# ---- the fuzzer ----

VARS = list(V)
FILTERS0 = ["length", "first", "last", "upper", "lower", "trim", "string", "list", "sort", "reverse", "unique",
            "tojson", "int", "float", "abs", "round", "capitalize", "title", "join", "max", "min", "sum", "count",
            "wordcount", "items", "dictsort", "default", "e", "select", "reject"]
TESTS = ["defined", "undefined", "none", "string", "number", "integer", "float", "mapping", "iterable",
         "sequence", "boolean", "true", "false", "odd", "even", "lower", "upper"]
SUBS = ["0", "-1", "1", "9", "'a'", "'k'", "1:", ":-1", "::-1", "1:2"]
LITS = ["0", "1", "-1", "2", "3", "0.5", "1.0", "2.5", "-0.0", "1e20", "''", "'a'", "'ab'", "'B'", "' x '", "'é'",
        "'ß'", "'1,2'", "none", "true", "false", "[]", "[1, 2]", "['b', 'a']", "{}", "{'k': 1}", "(1,)", "x"]


def gen(r, d=0):
    k = r.random()
    if d > 3 or k < 0.3:
        return r.choice(VARS) if r.random() < 0.6 else r.choice(LITS)
    k = r.random()
    a = lambda: gen(r, d + 1)  # noqa: E731
    if k < 0.25:
        return f"({a()} {r.choice(['+', '-', '*', '/', '//', '%', '~', '==', '!=', '<', '>', '<=', '>=', 'and', 'or', 'in', 'not in'])} {a()})"
    if k < 0.45:
        f = r.choice(FILTERS0)
        args = {"round": ["", "(1)", "(0, 'floor')"], "join": ["", "(',')"], "default": ["('d')", "('d', true)"],
                "int": ["", "(9)"], "sort": ["", "(reverse=true)"], "select": ["('odd')", "('string')", ""],
                "reject": ["('none')"], "tojson": ["", "(indent=1)", "(sort_keys=true)"]}.get(f, [""])
        return f"({a()}|{f}{r.choice(args)})"
    if k < 0.55:
        return f"({a()} is {'not ' if r.random() < 0.3 else ''}{r.choice(TESTS)})"
    if k < 0.65:
        return f"({a()})[{r.choice(SUBS)}]"
    if k < 0.75:
        return f"({a()}).{r.choice(['a', 'b', 'k', 'n', 'v', 'role', 'content', 'x', 'items', 'get'])}"
    if k < 0.85:
        m = r.choice(["strip()", "split()", "split(',')", "upper()", "lower()", "startswith('a')", "endswith('c')",
                      "replace('a', 'z')", "find('b')", "count('a')", "get('a')", "keys()", "values()", "items()",
                      "title()", "isdigit()", "lstrip('a')"])
        return f"({a()}).{m}"
    if k < 0.9:
        return f"(not {a()})"
    if k < 0.95:
        return f"({a()} if {a()} else {a()})"
    return f"[{a()}, {a()}]"


def fuzz_cases(n, seed):
    r = random.Random(seed)
    out = {}
    for i in range(n):
        e = gen(r)
        shape = r.random()
        if shape < 0.7:
            t = "{{ " + e + " }}"
        elif shape < 0.85:
            t = "{% if " + e + " %}T{% else %}F{% endif %}"
        else:
            t = "{% for v in " + e + " %}[{{ v }}|{{ loop.index }}]{% else %}E{% endfor %}"
        out[f"f_{i:05d}"] = t
    return out


def split_outputs(name, text):
    """{{ a }} {{ b }}: one case per output, so one raising expression hides no other (statements stay whole)"""
    if "{%" in text or "{#" in text:
        return {name: text}
    from jinja2 import Environment
    parts, cur, depth = [], [], 0
    for _, typ, value in Environment().lex(text):
        if typ == "variable_begin":
            cur, depth = [], 1
        elif typ == "variable_end":
            parts.append("{{ " + " ".join(cur) + " }}")
            depth = 0
        elif depth and typ != "whitespace":
            cur.append(value)
    if len(parts) <= 1:
        return {name: text}
    out = {name: text}
    for i, p in enumerate(parts):
        out[f"{name}.{i}"] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/chat/jinja")
    ap.add_argument("--fuzz", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    freeze_clock()
    from transformers.utils.chat_template_utils import _compile_jinja_template
    cases = {}
    for k, v in HAND.items():
        cases.update(split_outputs(f"h_{k}", v))
    cases.update(fuzz_cases(a.fuzz, a.seed))
    tvars = dict(V, bos_token="<s>", eos_token="</s>")
    n_ok = n_err = 0
    for name, text in cases.items():
        od = Path(a.out) / name
        od.mkdir(parents=True, exist_ok=True)
        (od / "template.jinja").write_text(text)
        (od / "t.in.json").write_text(json.dumps({"vars": tvars, "now": NOW}, ensure_ascii=False))
        for stale in (od / "t.txt", od / "t.err"):
            if stale.exists():
                stale.unlink()
        try:
            out = _compile_jinja_template(text).render(**tvars)
            (od / "t.txt").write_text(out)
            n_ok += 1
        except Exception as e:
            (od / "t.err").write_text(f"{type(e).__name__}: {str(e)[:300]}\n")
            n_err += 1
    print(f"{len(cases)} cases: {n_ok} render, {n_err} raise -> {a.out}")


if __name__ == "__main__":
    main()
