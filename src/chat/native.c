/* SPDX-License-Identifier: Apache-2.0 */
/* native.c: chat formats that ship as python code instead of a jinja template, ported line for line:
 *
 *   TOKS_CHAT_DSV32       DeepSeek-V3.2  encoding/encoding_dsv32.py   encode_messages()
 *   TOKS_CHAT_DSV4        DeepSeek-V4    encoding/encoding_dsv4.py    encode_messages(), as released (Flash, Pro)
 *   TOKS_CHAT_DSV4_0731   DeepSeek-V4    the revision in V4-Flash-0731 / V4-Pro-0813 (reasoning_effort low/high/max)
 *   TOKS_CHAT_DSV41       DeepSeek-V4.1  encoding/encoding.py         encode_messages() (images become its placeholder)
 *   TOKS_CHAT_KIMI_K3     Kimi-K3 / K3.1 tokenization_kimi.py apply_chat_template() over encoding_k3.py's segments
 *
 * Every error those functions raise (AssertionError, KeyError, TypeError, ...) is TOKS_CHAT_E_TEMPLATE here, named
 * as python names it; an input python accepts that toks does not follow is TOKS_E_UNSUPPORTED. Kimi-K3 renders
 * segments: its ids are each segment's own encode (control segments with special tokens allowed, text segments
 * with none), never one encode of the joined text. */
#include <stdio.h>
#include <stdlib.h>
#include "chat.h"

#define FAIL(...)  r_fail(s->r, TOKS_CHAT_E_TEMPLATE, 0, __VA_ARGS__)
#define UNSUP(...) r_fail(s->r, TOKS_E_UNSUPPORTED, 0, "unsupported: " __VA_ARGS__)

static const char V32_TOOLS[] = "## Tools\n"
    "\n"
    "You have access to a set of tools you can use to answer the user's question.\n"
    "You can invoke functions by writing a \"<{dsml_token}function_calls>\" block like the following as part of your reply to the user:\n"
    "<{dsml_token}function_calls>\n"
    "<{dsml_token}invoke name=\"$FUNCTION_NAME\">\n"
    "<{dsml_token}parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml_token}parameter>\n"
    "...\n"
    "</{dsml_token}invoke>\n"
    "<{dsml_token}invoke name=\"$FUNCTION_NAME2\">\n"
    "...\n"
    "</{dsml_token}invoke>\n"
    "</{dsml_token}function_calls>\n"
    "\n"
    "String and scalar parameters should be specified as is without any escaping or quotes, while lists and objects should use JSON format. The \"string\" attribute should be set to \"true\" for string type parameters and \"false\" for other types (numbers, booleans, arrays, objects).\n"
    "\n"
    "If the thinking_mode is enabled, then after function results you should strongly consider outputting a thinking block. Here is an example:\n"
    "\n"
    "<{dsml_token}function_calls>\n"
    "...\n"
    "</{dsml_token}function_calls>\n"
    "\n"
    "<function_results>\n"
    "...\n"
    "</function_results>\n"
    "\n"
    "{thinking_start_token}...thinking about results{thinking_end_token}\n"
    "\n"
    "Here are the functions available in JSONSchema format:\n"
    "<functions>\n"
    "{tool_schemas}\n"
    "</functions>\n"
    "";
static const char V4_TOOLS[] = "## Tools\n"
    "\n"
    "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{dsml_token}tool_calls>\" block like the following:\n"
    "\n"
    "<{dsml_token}tool_calls>\n"
    "<{dsml_token}invoke name=\"$TOOL_NAME\">\n"
    "<{dsml_token}parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml_token}parameter>\n"
    "...\n"
    "</{dsml_token}invoke>\n"
    "<{dsml_token}invoke name=\"$TOOL_NAME2\">\n"
    "...\n"
    "</{dsml_token}invoke>\n"
    "</{dsml_token}tool_calls>\n"
    "\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n"
    "\n"
    "If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.\n"
    "\n"
    "Otherwise, output directly after {thinking_end_token} with tool calls or final response.\n"
    "\n"
    "### Available Tool Schemas\n"
    "\n"
    "{tool_schemas}\n"
    "\n"
    "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
    "";
static const char V4_EFFORT_MAX[] = "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n"
    "Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n"
    "\n"
    "";
static const char V47_EFFORT_HIGH[] = "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n"
    "Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n"
    "\n"
    "";
static const char V47_EFFORT_MAX[] = "Reasoning Effort: Beyond maximum \xe2""\x80""\x94"" exhaustive, relentless, and uncompromising.\n"
    "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n"
    "Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n"
    "\n"
    "";
static const char V_RF[] = "## Response Format:\n"
    "\n"
    "You MUST strictly adhere to the following schema to reply:\n"
    "{schema}";

static const char V41_TOOLS[] = "## Tools\n"
    "\n"
    "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{dsml_token} calls>\" block like the following:\n"
    "\n"
    "<{dsml_token} calls>\n"
    "<{dsml_token} invoke name=\"$TOOL_NAME\">\n"
    "<{dsml_token} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml_token} parameter>\n"
    "...\n"
    "</{dsml_token} invoke>\n"
    "<{dsml_token} invoke name=\"$TOOL_NAME2\">\n"
    "...\n"
    "</{dsml_token} invoke>\n"
    "</{dsml_token} calls>\n"
    "\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n"
    "\n"
    "If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.\n"
    "\n"
    "Otherwise, output directly after {thinking_end_token} with tool calls or final response.\n"
    "\n"
    "### Available Tool Schemas\n"
    "\n"
    "{tool_schemas}\n"
    "\n"
    "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
    "";

#define BOS   "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"
#define EOS   "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"
#define DSML  "\xef\xbd\x9c" "DSML\xef\xbd\x9c"
#define USER_SP "<\xef\xbd\x9cUser\xef\xbd\x9c>"
#define ASSISTANT_SP "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>"
#define REMINDER_SP "<\xef\xbd\x9clatest_reminder\xef\xbd\x9c>"
#define SYSTEM_SP "<\xef\xbd\x9cSystem\xef\xbd\x9c>"
#define DS_IMAGE "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>"
#define THINK "<think>"
#define UNTHINK "</think>"

typedef struct nst {
    rstate  *r;
    outbuf  *o;
    outbuf  *segs;          /* kimi: per segment its start offset << 1 | special, uint64 each */
    uint32_t kind;
    int      thinking;      /* deepseek: thinking_mode == "thinking"; kimi: thinking */
    int      mode_ok;       /* deepseek: thinking_mode in ["chat", "thinking"] */
    int      drop;          /* deepseek v4: drop_thinking as render_message sees it */
    val      effort;        /* deepseek v4: reasoning_effort */
    const vlist *img;       /* kimi: image_prompts (NULL: None) */
    uint32_t img_i;
} nst;

/* ---- python helpers ------------------------------------------------------------------------------------------ */
static void put(nst *s, const char *z) { ob_put(s->r, s->o, z, strlen(z)); }
static void putn(nst *s, const void *p, size_t n) { ob_put(s->r, s->o, p, n); }
static void putv(nst *s, const val *v) { val n = v->t == VT_UNDEF ? v_none() : *v; py_str(s->r, s->o, &n); }   /* str(v) */
static int is_s(const val *v, const char *z)
{
    size_t n = strlen(z);
    return v->t == VT_STR && v->n == n && memcmp(v->u.s, z, n) == 0;
}
static val *dget(const val *d, const char *k) { return d->t == VT_DICT ? d_gets(d->u.d, k, strlen(k)) : NULL; }
static void need_dict(nst *s, const val *d)
{
    if (d->t != VT_DICT) FAIL("AttributeError: '%s' object has no attribute 'get'", py_type(d));
}
static val get(nst *s, const val *d, const char *k)                  /* d.get(k) */
{
    need_dict(s, d);
    val *v = dget(d, k);
    return v ? *v : v_none();
}
static val get_or(nst *s, const val *d, const char *k, val dflt)     /* d.get(k, dflt) */
{
    need_dict(s, d);
    val *v = dget(d, k);
    return v ? *v : dflt;
}
static int has(const val *d, const char *k) { return dget(d, k) != NULL; }
static val item(nst *s, const val *d, const char *k)                 /* d[k] */
{
    if (d->t == VT_DICT) {
        val *v = dget(d, k);
        if (!v) FAIL("KeyError: '%s'", k);
        return *v;
    }
    if (d->t == VT_LIST || d->t == VT_TUPLE) FAIL("TypeError: list indices must be integers or slices, not str");
    if (d->t == VT_STR) FAIL("TypeError: string indices must be integers, not 'str'");
    FAIL("TypeError: '%s' object is not subscriptable", py_type(d));
}
static val estr(void) { return v_str((const uint8_t *)"", 0); }
static val or_empty(const val *v) { return py_truth(v) ? *v : estr(); }    /* v or "" */
static vlist *iter_list(nst *s, const val *v)                        /* list(v) */
{
    if (v->t == VT_LIST || v->t == VT_TUPLE) return v->u.l;
    if (v->t == VT_DICT) {
        vlist *l = l_new(s->r, v->u.d->n + 1);
        for (uint32_t i = 0; i < v->u.d->n; i++) l_push(s->r, l, v->u.d->k[i]);
        return l;
    }
    if (v->t == VT_STR) {
        vlist *l = l_new(s->r, v->n + 1);
        for (size_t i = 0; i < v->n; ) {
            size_t k;
            u8_dec(v->u.s + i, v->n - i, &k);
            l_push(s->r, l, v_str(v->u.s + i, k));
            i += k;
        }
        return l;
    }
    FAIL("TypeError: '%s' object is not iterable", py_type(v));
}
static int64_t py_len(nst *s, const val *v)
{
    if (v->t == VT_LIST || v->t == VT_TUPLE) return v->u.l->n;
    if (v->t == VT_DICT) return v->u.d->n;
    if (v->t == VT_STR) return (int64_t)s_cplen(v);
    FAIL("TypeError: object of type '%s' has no len()", py_type(v));
}
static int hashable(const val *v)
{
    if (v->t == VT_LIST || v->t == VT_DICT) return 0;
    if (v->t == VT_TUPLE)
        for (uint32_t i = 0; i < v->u.l->n; i++) if (!hashable(&v->u.l->v[i])) return 0;
    return 1;
}
static void to_json(nst *s, const val *v) { py_json(s->r, s->o, v, 0, NULL, ", ", ": ", 0, 0, 0); }
static val dcopy(nst *s, const val *d, const char *drop)              /* dict(d), without key drop */
{
    vdict *n = d_new(s->r, d->u.d->n + 1);
    for (uint32_t i = 0; i < d->u.d->n; i++)
        if (!drop || !is_s(&d->u.d->k[i], drop)) d_set(s->r, n, d->u.d->k[i], d->u.d->v[i]);
    return v_dict(n);
}
static void dput(nst *s, val *d, const char *k, val v) { d_set(s->r, d->u.d, v_cstr(k), v); }

/* str.format over a template whose only fields are {dsml_token} {thinking_start_token} {thinking_end_token}
 * {tool_schemas} {schema}; *a is the tool schema list or the schema value */
static void fmt(nst *s, const char *t, const val *a, int joined)
{
    while (*t) {
        const char *b = strchr(t, '{');
        if (!b) { put(s, t); return; }
        putn(s, t, (size_t)(b - t));
        const char *e = strchr(b, '}');
        size_t n = (size_t)(e - b - 1);
        if (n == 10 && !memcmp(b + 1, "dsml_token", 10)) put(s, DSML);
        else if (n == 20 && !memcmp(b + 1, "thinking_start_token", 20)) put(s, THINK);
        else if (n == 18 && !memcmp(b + 1, "thinking_end_token", 18)) put(s, UNTHINK);
        else if (joined) {                                      /* "\n".join(to_json(t) for t in tools) */
            for (uint32_t i = 0; i < a->u.l->n; i++) {
                if (i) put(s, "\n");
                to_json(s, &a->u.l->v[i]);
            }
        } else to_json(s, a);
        t = e + 1;
    }
}

/* ---- deepseek ----------------------------------------------------------------------------------------------- */
static int64_t last_user(nst *s, const vlist *m)
{
    for (int64_t i = (int64_t)m->n - 1; i >= 0; i--) {
        val role = get(s, &m->v[i], "role");
        if (s->kind != TOKS_CHAT_DSV41) {
            if (is_s(&role, "user") || is_s(&role, "developer")) return i;
            continue;
        }
        if (!(is_s(&role, "user") || (is_s(&role, "system") && i > 0))) continue;
        val cb = get(s, &m->v[i], "content_blocks");           /* v4.1: a turn of tool results only is not one */
        if (py_truth(&cb)) {
            vlist *bl = iter_list(s, &cb);
            int any = 0;
            for (uint32_t j = 0; j < bl->n && !any; j++) {
                val t = get(s, &bl->v[j], "type");
                any = is_s(&t, "text") || is_s(&t, "image") || is_s(&t, "image_url");
            }
            if (!any) continue;
        }
        return i;
    }
    return -1;
}

/* ---- deepseek v4.1 tool names: "namespace::name" ---- */
static int contains(nst *s, const val *hay, const char *needle)      /* needle in hay */
{
    size_t n = strlen(needle);
    if (hay->t == VT_STR) {
        for (size_t i = 0; i + n <= hay->n; i++) if (!memcmp(hay->u.s + i, needle, n)) return 1;
        return 0;
    }
    if (hay->t == VT_LIST || hay->t == VT_TUPLE) {
        for (uint32_t i = 0; i < hay->u.l->n; i++) if (is_s(&hay->u.l->v[i], needle)) return 1;
        return 0;
    }
    if (hay->t == VT_DICT) return dget(hay, needle) != NULL;
    FAIL("TypeError: argument of type '%s' is not iterable", py_type(hay));
}
static val split_name(nst *s, val name, val *ns)                     /* _split_tool_name: the bare name; *ns */
{
    if (name.t != VT_STR) FAIL("AttributeError: '%s' object has no attribute 'partition'", py_type(&name));
    for (uint32_t i = 0; i + 2 <= name.n; i++) {
        if (name.u.s[i] != ':' || name.u.s[i + 1] != ':') continue;
        val prefix = v_str(name.u.s, i);
        if (!(ns->t == VT_NONE || py_eq(ns, &prefix))) FAIL("AssertionError: Conflicting tool namespaces");
        *ns = prefix;
        name = v_str(name.u.s + i + 2, name.n - i - 2);
        break;
    }
    if (contains(s, &name, "::")) FAIL("AssertionError: Tool name must not contain '::'");
    if (ns->t != VT_NONE && contains(s, ns, "::")) FAIL("AssertionError: Tool namespace must not contain '::'");
    return name;
}
static val enc_name(nst *s, const val *tool)                         /* _tool_name_for_encoding */
{
    val ns = get(s, tool, "namespace");
    if (ns.t == VT_DICT) ns = item(s, &ns, "name");
    val name = split_name(s, item(s, tool, "name"), &ns);
    if (ns.t == VT_NONE) return name;
    outbuf b = OB_TEMP;
    py_str(s->r, &b, &ns);
    ob_put(s->r, &b, "::", 2);
    ob_put(s->r, &b, name.u.s, name.n);
    val x = ob_take(s->r, &b);
    ob_free(&b);
    return x;
}
static val *at(nst *s, const vlist *m, int64_t i)                     /* messages[i], python's negative index */
{
    if (i < 0) i += m->n;
    if (i < 0 || i >= (int64_t)m->n) FAIL("IndexError: list index out of range");
    return &m->v[i];
}
static vlist *tools_fns(nst *s, const val *tools)                    /* [tool["function"] for tool in tools] */
{
    vlist *in = iter_list(s, tools), *l = l_new(s->r, in->n + 1);
    for (uint32_t i = 0; i < in->n; i++) {
        val f = item(s, &in->v[i], "function");
        if (s->kind == TOKS_CHAT_DSV41) {                       /* v4.1: namespace-qualified names */
            if (f.t != VT_DICT) UNSUP("deepseek-v4.1: a tool function that is not an object");
            f = dcopy(s, &f, NULL);
            val tns = get(s, &in->v[i], "namespace");
            if (tns.t != VT_NONE) dput(s, &f, "namespace", tns);
            dput(s, &f, "name", enc_name(s, &f));
            val ns = get(s, &f, "namespace");
            f = dcopy(s, &f, "namespace");
            if (ns.t == VT_DICT) {
                val nd = get(s, &ns, "description");
                if (py_truth(&nd)) {
                    val fd = get(s, &f, "description");
                    fd = or_empty(&fd);
                    if (nd.t != VT_STR || fd.t != VT_STR) FAIL("TypeError: can only concatenate str to str");
                    outbuf b = OB_TEMP;
                    ob_put(s->r, &b, nd.u.s, nd.n);
                    ob_put(s->r, &b, "\n", 1);
                    ob_put(s->r, &b, fd.u.s, fd.n);
                    dput(s, &f, "description", ob_take(s->r, &b));
                    ob_free(&b);
                }
            }
        }
        l_push(s->r, l, f);
    }
    return l;
}
typedef struct tcall { val name, args, ns; } tcall;
static tcall *calls_of(nst *s, const val *tcs, uint32_t *n)          /* tool_calls_from_openai_format */
{
    vlist *in = iter_list(s, tcs);
    tcall *c = ar_alloc(&s->r->ar, (in->n + 1) * sizeof *c);
    for (uint32_t i = 0; i < in->n; i++) {
        val f = item(s, &in->v[i], "function");
        c[i].name = item(s, &f, "name");
        f = item(s, &in->v[i], "function");
        c[i].ns = v_none();
        if (s->kind == TOKS_CHAT_DSV41) {
            val ns = get(s, &in->v[i], "namespace");
            if (!py_truth(&ns)) ns = get(s, &f, "namespace");
            c[i].name = split_name(s, c[i].name, &ns);
            c[i].ns = ns;
        }
        c[i].args = item(s, &f, "arguments");
    }
    *n = in->n;
    return c;
}
static void tools_block(nst *s, const val *tools)                    /* "\n\n" + render_tools(...) */
{
    vlist *fns = tools_fns(s, tools);
    val l = v_list(fns);
    put(s, "\n\n");
    fmt(s, s->kind == TOKS_CHAT_DSV32 ? V32_TOOLS : s->kind == TOKS_CHAT_DSV41 ? V41_TOOLS : V4_TOOLS, &l, 1);
}
static void rf_block(nst *s, const val *rf) { put(s, "\n\n"); fmt(s, V_RF, rf, 0); }

/* encode_arguments_to_dsml */
static void dsml_args(nst *s, const tcall *c)
{
    val a = c->args, args;
    if (s->kind == TOKS_CHAT_DSV41) {                           /* v4.1: a dict, or json (twice decoded at most) */
        args = a;
        for (int k = 0; k < 2 && args.t != VT_DICT && args.t == VT_STR; k++) {
            val t;
            int rc = json_to_val(s->r, args.u.s, args.n, &t);
            if (rc == TOKS_E_UNSUPPORTED) UNSUP("tool call arguments with a lone surrogate or nesting beyond 512");
            if (rc != 0) break;
            args = t;
        }
        if (args.t != VT_DICT) {
            vdict *d = d_new(s->r, 2);
            d_set(s->r, d, v_cstr("arguments"), a);
            args = v_dict(d);
        }
        goto have;
    }
    int jrc = a.t == VT_STR ? json_to_val(s->r, a.u.s, a.n, &args) : TOKS_E_FORMAT, ok = jrc == 0;
    if (jrc == TOKS_E_UNSUPPORTED) UNSUP("tool call arguments with a lone surrogate or nesting beyond 512");
    if (!ok) {
        if (s->kind == TOKS_CHAT_DSV32) {
            if (a.t != VT_STR) FAIL("TypeError: the JSON object must be str, bytes or bytearray, not %s", py_type(&a));
            FAIL("JSONDecodeError: tool call arguments are not json");
        }
        vdict *d = d_new(s->r, 2);                              /* v4: except Exception: {"arguments": ...} */
        d_set(s->r, d, v_cstr("arguments"), a);
        args = v_dict(d);
    }
have:
    if (args.t != VT_DICT) FAIL("AttributeError: '%s' object has no attribute 'items'", py_type(&args));
    int v41 = s->kind == TOKS_CHAT_DSV41;
    for (uint32_t i = 0; i < args.u.d->n; i++) {
        const val *k = &args.u.d->k[i], *v = &args.u.d->v[i];
        if (i) put(s, "\n");
        put(s, v41 ? "<" DSML " parameter name=\"" : "<" DSML "parameter name=\"");
        putv(s, k);
        put(s, v->t == VT_STR ? "\" string=\"true\">" : "\" string=\"false\">");
        if (v->t == VT_STR) putv(s, v); else to_json(s, v);
        put(s, v41 ? "</" DSML " parameter>" : "</" DSML "parameter>");
    }
}
static void dsml_calls(nst *s, const val *tcs)
{
    uint32_t n;
    tcall *c = calls_of(s, tcs, &n);
    int v41 = s->kind == TOKS_CHAT_DSV41;
    put(s, s->kind == TOKS_CHAT_DSV32 ? "\n\n<" DSML "function_calls>\n" : v41 ? "\n\n<" DSML " calls>\n"
           : "\n\n<" DSML "tool_calls>\n");
    for (uint32_t i = 0; i < n; i++) {
        if (i) put(s, "\n");
        put(s, v41 ? "<" DSML " invoke name=\"" : "<" DSML "invoke name=\"");
        if (v41) {
            vdict *t = d_new(s->r, 3);
            d_set(s->r, t, v_cstr("name"), c[i].name);
            if (c[i].ns.t != VT_NONE) d_set(s->r, t, v_cstr("namespace"), c[i].ns);
            val tv = v_dict(t), nm = enc_name(s, &tv);
            putv(s, &nm);
        } else {
            putv(s, &c[i].name);
        }
        put(s, "\">\n");
        dsml_args(s, &c[i]);
        put(s, v41 ? "\n</" DSML " invoke>" : "\n</" DSML "invoke>");
    }
    put(s, s->kind == TOKS_CHAT_DSV32 ? "\n</" DSML "function_calls>" : v41 ? "\n</" DSML " calls>"
           : "\n</" DSML "tool_calls>");
}

static void v32_message(nst *s, int64_t index, const vlist *m)
{
    if (!(index >= 0 && index < (int64_t)m->n)) FAIL("AssertionError");
    if (!s->mode_ok) FAIL("AssertionError: Invalid thinking_mode");
    const val *msg = &m->v[index];
    int64_t lu = last_user(s, m);
    val role = get(s, msg, "role"), content = get(s, msg, "content"), tools = get(s, msg, "tools");
    val rf = get(s, msg, "response_format"), tcs = get(s, msg, "tool_calls"), rc = get(s, msg, "reasoning_content");
    if (py_truth(&tools)) tools_fns(s, &tools);
    if (py_truth(&tcs)) { uint32_t n; calls_of(s, &tcs, &n); }
    if (is_s(&role, "system")) {
        val c = or_empty(&content);
        putv(s, &c);
        if (py_truth(&tools)) tools_block(s, &tools);
        if (py_truth(&rf)) rf_block(s, &rf);
    } else if (is_s(&role, "developer")) {
        if (!py_truth(&content)) FAIL("AssertionError: Invalid message for role `developer`");
        put(s, USER_SP);
        if (py_truth(&tools)) tools_block(s, &tools);
        if (py_truth(&rf)) rf_block(s, &rf);
        put(s, "\n\n# The user's message is: ");
        putv(s, &content);
        put(s, ASSISTANT_SP);
        put(s, index == lu && s->thinking ? THINK : UNTHINK);
    } else if (is_s(&role, "user")) {
        put(s, USER_SP);
        putv(s, &content);
        put(s, ASSISTANT_SP);
        put(s, index == lu && s->thinking ? THINK : UNTHINK);
    } else if (is_s(&role, "tool")) {
        int64_t prev = index - 1;
        val *am = at(s, m, prev);
        for (;;) {
            if (!(prev >= 0)) break;
            val r2 = get(s, am, "role");
            if (!is_s(&r2, "tool")) break;
            prev--;
            am = at(s, m, prev);
        }
        if (!(index == 0 || prev >= 0)) FAIL("AssertionError: Invalid messages");
        if (index != 0) {
            val r2 = get(s, am, "role");
            if (!is_s(&r2, "assistant")) FAIL("AssertionError: Invalid messages");
        }
        int64_t order = index - prev;
        val atc = get(s, am, "tool_calls");
        if (!py_truth(&atc) || py_len(s, &atc) < order) FAIL("AssertionError: No tool calls but found tool output");
        if (order == 1) put(s, "\n\n<function_results>");
        put(s, "\n<result>");
        putv(s, &content);
        put(s, "</result>");
        if (order == py_len(s, &atc)) {
            put(s, "\n</function_results>");
            put(s, index >= lu && s->thinking ? "\n\n" THINK : "\n\n" UNTHINK);
        }
    } else if (is_s(&role, "assistant")) {
        size_t mark = s->o->n;
        if (py_truth(&tcs)) dsml_calls(s, &tcs);                 /* rendered first (python's order), moved below */
        size_t tcn = s->o->n - mark;
        uint8_t *tc = ar_alloc(&s->r->ar, tcn + 1);
        memcpy(tc, s->o->p + mark, tcn);
        s->o->n = mark;
        if (s->thinking && index > lu) {
            if (!py_truth(&rc) && !py_truth(&tcs)) FAIL("AssertionError: invalid message without reasoning_content/tool_calls after last user message");
            val r2 = or_empty(&rc);
            putv(s, &r2);
            put(s, UNTHINK);
        }
        val c = or_empty(&content);
        putv(s, &c);
        putn(s, tc, tcn);
        put(s, EOS);
    } else {
        FAIL("NotImplementedError: Unknown role");
    }
}

static vlist *v32_drop(nst *s, const vlist *m)                       /* drop_thinking_messages */
{
    int64_t lu = last_user(s, m);
    vlist *o = l_new(s->r, m->n + 1);
    for (uint32_t i = 0; i < m->n; i++) {
        val role = get(s, &m->v[i], "role");
        if (is_s(&role, "user") || is_s(&role, "system") || is_s(&role, "tool") || (int64_t)i >= lu)
            l_push(s->r, o, m->v[i]);
        else if (is_s(&role, "assistant"))
            l_push(s->r, o, dcopy(s, &m->v[i], "reasoning_content"));
    }
    return o;
}

/* ---- deepseek v4 ---- */
static void v4_effort(nst *s, int64_t index, const val *role)
{
    val e = s->effort;
    if (s->kind == TOKS_CHAT_DSV41) {                           /* render_reasoning_effort, then the system token */
        if (e.t == VT_NONE) e = v_cstr("high");
        int64_t budget = 0;
        if (e.t == VT_INT && e.u.i >= 1 && e.u.i <= 100) budget = e.u.i;
        else {
            if (!hashable(&e)) FAIL("TypeError: unhashable type: '%s'", py_type(&e));
            budget = is_s(&e, "low") ? 50 : is_s(&e, "high") ? 75 : is_s(&e, "max") ? 100 : 0;
            if (!budget) FAIL("AssertionError: Invalid reasoning effort for deepseek_v41");
        }
        int ep = index == 0 && s->thinking;
        if (index == 0 && (ep || is_s(role, "system"))) put(s, SYSTEM_SP);
        if (ep) {
            char b[160];
            snprintf(b, sizeof b, "Reasoning Effort: %lld (range 1-100, the higher the value, the more thorough the "
                                  "reasoning)\n\n", (long long)budget);
            put(s, b);
        }
        return;
    }
    if (s->kind == TOKS_CHAT_DSV4) {
        if (!(e.t == VT_NONE || is_s(&e, "max") || is_s(&e, "high"))) FAIL("AssertionError: Invalid reasoning effort");
        if (index == 0 && s->thinking && is_s(&e, "max")) put(s, V4_EFFORT_MAX);
        return;
    }
    if (!py_truth(&e)) e = v_cstr("low");
    if (!hashable(&e)) FAIL("TypeError: unhashable type: '%s'", py_type(&e));
    if (!(is_s(&e, "low") || is_s(&e, "high") || is_s(&e, "max"))) FAIL("AssertionError: Invalid reasoning effort");
    if (index == 0 && s->thinking) put(s, is_s(&e, "high") ? V47_EFFORT_HIGH : is_s(&e, "max") ? V47_EFFORT_MAX : "");
}

static void join_check(nst *s, const val *p)
{
    if (p->t != VT_STR) FAIL("TypeError: sequence item: expected str instance, %s found", py_type(p));
}

static void v4_user_blocks(nst *s, const val *blocks)
{
    vlist *bl = iter_list(s, blocks);
    for (uint32_t i = 0; i < bl->n; i++) {
        const val *b = &bl->v[i];
        val bt = get(s, b, "type");
        if (i) put(s, "\n\n");
        if (is_s(&bt, "text")) {
            val t = get_or(s, b, "text", estr());
            join_check(s, &t);
            putv(s, &t);
        } else if (is_s(&bt, "tool_result")) {
            val tc = get_or(s, b, "content", estr());
            put(s, "<tool_result>");
            if (tc.t == VT_LIST) {
                for (uint32_t j = 0; j < tc.u.l->n; j++) {
                    const val *x = &tc.u.l->v[j];
                    val xt = get(s, x, "type");
                    if (j) put(s, "\n\n");
                    if (is_s(&xt, "text")) {
                        val t = get_or(s, x, "text", estr());
                        join_check(s, &t);
                        putv(s, &t);
                    } else {
                        put(s, "[Unsupported ");
                        putv(s, &xt);
                        put(s, "]");
                    }
                }
            } else {
                putv(s, &tc);
            }
            put(s, "</tool_result>");
        } else {
            put(s, "[Unsupported ");
            putv(s, &bt);
            put(s, "]");
        }
    }
}

static void v4_message(nst *s, int64_t index, const vlist *m)
{
    if (!(index >= 0 && index < (int64_t)m->n)) FAIL("AssertionError");
    if (!s->mode_ok) FAIL("AssertionError: Invalid thinking_mode");
    const val *msg = &m->v[index];
    int64_t lu = last_user(s, m);
    val role = get(s, msg, "role"), content = get(s, msg, "content"), tools = get(s, msg, "tools");
    val rf = get(s, msg, "response_format"), tcs = get(s, msg, "tool_calls"), rc = get(s, msg, "reasoning_content");
    val wo_eos = get_or(s, msg, "wo_eos", v_bool(0));
    if (py_truth(&tools)) tools_fns(s, &tools);
    if (py_truth(&tcs)) { uint32_t n; calls_of(s, &tcs, &n); }
    v4_effort(s, index, &role);
    int v41 = s->kind == TOKS_CHAT_DSV41;
    if (is_s(&role, "system")) {
        if (v41 && index > 0) put(s, SYSTEM_SP);
        val c = or_empty(&content);
        putv(s, &c);
        if (py_truth(&tools)) tools_block(s, &tools);
        if (py_truth(&rf)) rf_block(s, &rf);
    } else if (is_s(&role, "developer") && !v41) {
        if (!py_truth(&content)) FAIL("AssertionError: Invalid message for role `developer`");
        if (content.t != VT_STR) FAIL("TypeError: can only concatenate str (not \"%s\") to str", py_type(&content));
        put(s, USER_SP);
        putv(s, &content);
        if (py_truth(&tools)) tools_block(s, &tools);
        if (py_truth(&rf)) rf_block(s, &rf);
    } else if (is_s(&role, "user")) {
        put(s, USER_SP);
        val cb = get(s, msg, "content_blocks");
        if (py_truth(&cb)) v4_user_blocks(s, &cb);
        else { val c = or_empty(&content); putv(s, &c); }
    } else if (is_s(&role, "latest_reminder")) {
        put(s, REMINDER_SP);
        putv(s, &content);
    } else if (is_s(&role, "tool")) {
        FAIL("NotImplementedError: deepseek_v4 merges tool messages into user");
    } else if (is_s(&role, "assistant")) {
        size_t mark = s->o->n;
        if (py_truth(&tcs)) dsml_calls(s, &tcs);
        size_t tcn = s->o->n - mark;
        uint8_t *tc = ar_alloc(&s->r->ar, tcn + 1);
        memcpy(tc, s->o->p + mark, tcn);
        s->o->n = mark;
        int prev_task = 0;
        if (index - 1 >= 0) { val t = get(s, &m->v[index - 1], "task"); prev_task = t.t != VT_NONE; }
        if (s->thinking && !prev_task && (!s->drop || index > lu)) {
            val r2 = or_empty(&rc);
            putv(s, &r2);
            put(s, UNTHINK);
        }
        val c = or_empty(&content);
        putv(s, &c);
        putn(s, tc, tcn);
        if (!py_truth(&wo_eos)) put(s, EOS);
    } else {
        FAIL("NotImplementedError: Unknown role");
    }
    if (index + 1 < (int64_t)m->n) {
        val nr = get(s, &m->v[index + 1], "role");
        if (!is_s(&nr, "assistant") && !is_s(&nr, "latest_reminder")) return;
    }
    val task = get(s, msg, "task");
    if (task.t != VT_NONE) {
        static const char *const names[] = {"action", "query", "authority", "domain", "title", "read_url"};
        static const char *const toks[] = {"<\xef\xbd\x9c" "action\xef\xbd\x9c>", "<\xef\xbd\x9cquery\xef\xbd\x9c>",
            "<\xef\xbd\x9c" "authority\xef\xbd\x9c>", "<\xef\xbd\x9c" "domain\xef\xbd\x9c>",
            "<\xef\xbd\x9ctitle\xef\xbd\x9c>", "<\xef\xbd\x9cread_url\xef\xbd\x9c>"};
        if (!hashable(&task)) FAIL("TypeError: unhashable type: '%s'", py_type(&task));
        int k = -1;
        for (int i = 0; i < 6; i++) if (is_s(&task, names[i])) k = i;
        if (k < 0) FAIL("AssertionError: Invalid task");
        if (k != 0) put(s, toks[k]);
        else { put(s, ASSISTANT_SP); put(s, s->thinking ? THINK : UNTHINK); put(s, toks[0]); }
    } else if (v41 ? is_s(&role, "user") || (is_s(&role, "system") && index > 0)
                   : is_s(&role, "user") || is_s(&role, "developer")) {
        put(s, ASSISTANT_SP);
        if (!s->drop && s->thinking) put(s, THINK);
        else if (s->drop && s->thinking && index >= lu) put(s, THINK);
        else put(s, UNTHINK);
    }
}

static vlist *v4_merge(nst *s, const vlist *m)                       /* merge_tool_messages */
{
    vlist *o = l_new(s->r, m->n + 1);
    for (uint32_t i = 0; i < m->n; i++) {
        const val *msg = &m->v[i];
        val role = get(s, msg, "role");
        val *last = o->n ? &o->v[o->n - 1] : NULL;
        int last_user = 0;
        if (last) { val lr = get(s, last, "role"); last_user = is_s(&lr, "user") && has(last, "content_blocks"); }
        if (is_s(&role, "tool")) {
            vdict *b = d_new(s->r, 4);
            d_set(s->r, b, v_cstr("type"), v_cstr("tool_result"));
            d_set(s->r, b, v_cstr("tool_use_id"), get_or(s, msg, "tool_call_id", estr()));
            d_set(s->r, b, v_cstr("content"), get_or(s, msg, "content", estr()));
            if (last_user) { l_push(s->r, dget(last, "content_blocks")->u.l, v_dict(b)); continue; }
            vdict *u = d_new(s->r, 2);
            vlist *bl = l_new(s->r, 4);
            l_push(s->r, bl, v_dict(b));
            d_set(s->r, u, v_cstr("role"), v_cstr("user"));
            d_set(s->r, u, v_cstr("content_blocks"), v_list(bl));
            l_push(s->r, o, v_dict(u));
        } else if (is_s(&role, "user")) {
            vdict *b = d_new(s->r, 2);
            d_set(s->r, b, v_cstr("type"), v_cstr("text"));
            d_set(s->r, b, v_cstr("text"), get_or(s, msg, "content", estr()));
            if (last_user) {
                val t = get(s, last, "task");
                if (t.t == VT_NONE) { l_push(s->r, dget(last, "content_blocks")->u.l, v_dict(b)); continue; }
            }
            vdict *u = d_new(s->r, 6);
            vlist *bl = l_new(s->r, 4);
            l_push(s->r, bl, v_dict(b));
            d_set(s->r, u, v_cstr("role"), v_cstr("user"));
            d_set(s->r, u, v_cstr("content"), get_or(s, msg, "content", estr()));
            d_set(s->r, u, v_cstr("content_blocks"), v_list(bl));
            static const char *const keep[] = {"task", "wo_eos", "mask"};
            for (int k = 0; k < 3; k++) if (has(msg, keep[k])) d_set(s->r, u, v_cstr(keep[k]), *dget(msg, keep[k]));
            l_push(s->r, o, v_dict(u));
        } else {
            l_push(s->r, o, *msg);
        }
    }
    return o;
}

/* sort_tool_results_by_call_order: {tool call id: its index} keyed with python's dict equality */
typedef struct idmap { vlist *k; int64_t *v; uint32_t n, cap; } idmap;
static int64_t *idmap_find(nst *s, idmap *m, const val *k)
{
    if (!hashable(k)) FAIL("TypeError: unhashable type: '%s'", py_type(k));
    for (uint32_t i = 0; i < m->n; i++) if (py_eq(&m->k->v[i], k)) return &m->v[i];
    return NULL;
}
static void v4_sort(nst *s, vlist *m)
{
    idmap ord = {0};
    for (uint32_t i = 0; i < m->n; i++) {
        val *msg = &m->v[i];
        val role = get(s, msg, "role"), tcs = get(s, msg, "tool_calls");
        if (is_s(&role, "assistant") && py_truth(&tcs)) {
            vlist *tl = iter_list(s, &tcs);
            ord.k = l_new(s->r, tl->n + 1);
            ord.v = ar_alloc(&s->r->ar, (tl->n + 1) * sizeof *ord.v);
            ord.n = 0;
            for (uint32_t j = 0; j < tl->n; j++) {
                val id = get(s, &tl->v[j], "id");
                if (!py_truth(&id)) {
                    val f = get_or(s, &tl->v[j], "function", v_dict(d_new(s->r, 1)));
                    id = get_or(s, &f, "id", estr());
                }
                if (!py_truth(&id)) continue;
                int64_t *e = idmap_find(s, &ord, &id);
                if (e) *e = j;
                else { l_push(s->r, ord.k, id); ord.v[ord.n++] = j; }
            }
        } else if (is_s(&role, "user")) {
            val cb = get(s, msg, "content_blocks");
            if (!py_truth(&cb)) continue;
            vlist *bl = iter_list(s, &cb);
            uint32_t nt = 0;
            for (uint32_t j = 0; j < bl->n; j++) { val t = get(s, &bl->v[j], "type"); nt += is_s(&t, "tool_result") ? 1u : 0u; }
            if (nt <= 1 || ord.n == 0) continue;
            val *tb = ar_alloc(&s->r->ar, nt * sizeof *tb);
            int64_t *key = ar_alloc(&s->r->ar, nt * sizeof *key);
            uint32_t k = 0;
            for (uint32_t j = 0; j < bl->n; j++) {
                val t = get(s, &bl->v[j], "type");
                if (!is_s(&t, "tool_result")) continue;
                val id = get_or(s, &bl->v[j], "tool_use_id", estr());
                int64_t *e = idmap_find(s, &ord, &id);
                tb[k] = bl->v[j];
                key[k++] = e ? *e : 0;
            }
            for (uint32_t a = 1; a < nt; a++) {                 /* stable insertion sort */
                val x = tb[a];
                int64_t kx = key[a];
                uint32_t b = a;
                while (b > 0 && key[b - 1] > kx) { tb[b] = tb[b - 1]; key[b] = key[b - 1]; b--; }
                tb[b] = x;
                key[b] = kx;
            }
            vlist *nb = l_new(s->r, bl->n + 1);
            k = 0;
            for (uint32_t j = 0; j < bl->n; j++) {
                val t = get(s, &bl->v[j], "type");
                l_push(s->r, nb, is_s(&t, "tool_result") ? tb[k++] : bl->v[j]);
            }
            *dget(msg, "content_blocks") = v_list(nb);
        }
    }
}
static vlist *v4_drop(nst *s, const vlist *m)                        /* _drop_thinking_messages */
{
    int64_t lu = last_user(s, m);
    vlist *o = l_new(s->r, m->n + 1);
    for (uint32_t i = 0; i < m->n; i++) {
        val role = get(s, &m->v[i], "role");
        if (is_s(&role, "user") || is_s(&role, "system") || is_s(&role, "tool") || is_s(&role, "latest_reminder")
            || is_s(&role, "direct_search_results") || (int64_t)i >= lu)
            l_push(s->r, o, m->v[i]);
        else if (is_s(&role, "assistant"))
            l_push(s->r, o, dcopy(s, &m->v[i], "reasoning_content"));
    }
    return o;
}

/* ---- deepseek v4.1 preprocessing ---- */
static void v41_validate(nst *s, const val *msg)                     /* _validate_no_image_sp_tokens */
{
    val c = get(s, msg, "content"), rc = get(s, msg, "reasoning_content");
    if (c.t == VT_STR && contains(s, &c, DS_IMAGE)) FAIL("ValueError: Message content contains image special token");
    if (rc.t == VT_STR && contains(s, &rc, DS_IMAGE)) FAIL("ValueError: reasoning_content contains image special token");
}
static vlist *v41_merge(nst *s, const vlist *m)                      /* merge_tool_messages */
{
    vlist *o = l_new(s->r, m->n + 1);
    for (uint32_t i = 0; i < m->n; i++) {
        const val *msg = &m->v[i];
        val role = get(s, msg, "role");
        val *last = o->n ? &o->v[o->n - 1] : NULL;
        int last_user = 0;
        if (last) { val lr = get(s, last, "role"); last_user = is_s(&lr, "user") && has(last, "content_blocks"); }
        if (is_s(&role, "tool")) {
            val content = get_or(s, msg, "content", estr()), cb = get(s, msg, "content_blocks"), c = get(s, msg, "content");
            if (py_truth(&cb) && c.t != VT_STR) content = cb;
            vdict *b = d_new(s->r, 4);
            d_set(s->r, b, v_cstr("type"), v_cstr("tool_result"));
            d_set(s->r, b, v_cstr("tool_use_id"), get_or(s, msg, "tool_call_id", estr()));
            d_set(s->r, b, v_cstr("content"), content);
            val *lcb = last_user ? dget(last, "content_blocks") : NULL;
            if (lcb) {
                if (lcb->t != VT_LIST) UNSUP("deepseek-v4.1: content_blocks that are not a list");
                vlist *nl = l_new(s->r, lcb->u.l->n + 2);
                for (uint32_t k = 0; k < lcb->u.l->n; k++) l_push(s->r, nl, lcb->u.l->v[k]);
                l_push(s->r, nl, v_dict(b));
                *lcb = v_list(nl);
                continue;
            }
            vdict *u = d_new(s->r, 2);
            vlist *bl = l_new(s->r, 4);
            l_push(s->r, bl, v_dict(b));
            d_set(s->r, u, v_cstr("role"), v_cstr("user"));
            d_set(s->r, u, v_cstr("content_blocks"), v_list(bl));
            l_push(s->r, o, v_dict(u));
        } else if (is_s(&role, "user")) {
            val cb = get(s, msg, "content_blocks");
            if (cb.t == VT_NONE) {
                val content = get_or(s, msg, "content", estr());
                if (content.t == VT_LIST) cb = content;
                else {
                    vdict *b = d_new(s->r, 2);
                    d_set(s->r, b, v_cstr("type"), v_cstr("text"));
                    d_set(s->r, b, v_cstr("text"), content);
                    vlist *bl = l_new(s->r, 2);
                    l_push(s->r, bl, v_dict(b));
                    cb = v_list(bl);
                }
            }
            if (last_user) {
                val t = get(s, last, "task");
                if (t.t == VT_NONE) {
                    val *lcb = dget(last, "content_blocks");
                    if (lcb->t != VT_LIST) UNSUP("deepseek-v4.1: content_blocks that are not a list");
                    vlist *add = iter_list(s, &cb), *nl = l_new(s->r, lcb->u.l->n + add->n + 1);
                    for (uint32_t k = 0; k < lcb->u.l->n; k++) l_push(s->r, nl, lcb->u.l->v[k]);
                    for (uint32_t k = 0; k < add->n; k++) l_push(s->r, nl, add->v[k]);
                    *lcb = v_list(nl);
                    continue;
                }
            }
            val n = dcopy(s, msg, NULL);
            dput(s, &n, "content_blocks", cb);
            l_push(s->r, o, n);
        } else {
            l_push(s->r, o, *msg);
        }
    }
    return o;
}
static void v41_image(nst *s, const val *b)                          /* _extract_image's checks */
{
    val t = get(s, b, "type");
    if (is_s(&t, "image_url")) {
        val iu = get(s, b, "image_url"), url;
        if (iu.t == VT_STR) url = iu;
        else if (!py_truth(&iu)) url = estr();
        else url = get_or(s, &iu, "url", estr());
        if (py_truth(&url)) return;
    } else {
        static const char *const keys[] = {"source", "url", "data"};
        for (int k = 0; k < 3; k++) { val *v = dget(b, keys[k]); if (v && py_truth(v)) return; }
    }
    FAIL("ValueError: Image block does not contain a valid source");
}
static val v41_blocks(nst *s, const val *blocks)                     /* _process_image_blocks */
{
    vlist *in = iter_list(s, blocks), *o = l_new(s->r, in->n + 1);
    for (uint32_t i = 0; i < in->n; i++) {
        const val *b = &in->v[i];
        if (b->t != VT_DICT) { l_push(s->r, o, *b); continue; }
        val t = get(s, b, "type");
        if (is_s(&t, "image") || is_s(&t, "image_url")) {
            vdict *x = d_new(s->r, 2);
            d_set(s->r, x, v_cstr("type"), v_cstr("text"));
            d_set(s->r, x, v_cstr("text"), v_cstr(DS_IMAGE));
            v41_image(s, b);
            l_push(s->r, o, v_dict(x));
            continue;
        }
        val c = get(s, b, "content");
        if (is_s(&t, "tool_result") && c.t == VT_LIST) {
            val nb = dcopy(s, b, NULL);
            dput(s, &nb, "content", v41_blocks(s, &c));
            l_push(s->r, o, nb);
            continue;
        }
        if (is_s(&t, "text")) {
            val tx = get(s, b, "text");
            tx = or_empty(&tx);
            if (contains(s, &tx, DS_IMAGE)) FAIL("ValueError: Text block contains image placeholder");
        }
        l_push(s->r, o, *b);
    }
    return v_list(o);
}
static vlist *v41_images(nst *s, const vlist *m)                     /* process_image_messages */
{
    vlist *o = l_new(s->r, m->n + 1);
    for (uint32_t i = 0; i < m->n; i++) {
        need_dict(s, &m->v[i]);
        v41_validate(s, &m->v[i]);
        val n = dcopy(s, &m->v[i], NULL);
        val c = get(s, &n, "content");
        if (c.t == VT_LIST && !has(&n, "content_blocks")) {
            n = dcopy(s, &n, "content");
            dput(s, &n, "content_blocks", c);
        }
        val cb = get(s, &n, "content_blocks");
        if (py_truth(&cb)) {
            val nb = v41_blocks(s, &cb);
            dput(s, &n, "content_blocks", nb);
            val c2 = get(s, &n, "content");
            if (c2.t != VT_STR) {
                outbuf b = OB_TEMP;
                uint32_t k = 0;
                for (uint32_t j = 0; j < nb.u.l->n; j++) {
                    const val *x = &nb.u.l->v[j];
                    if (x->t != VT_DICT) continue;
                    val t = get(s, x, "type");
                    if (!is_s(&t, "text")) continue;
                    val tx = get_or(s, x, "text", estr());
                    join_check(s, &tx);
                    if (k++) ob_put(s->r, &b, "\n\n", 2);
                    ob_put(s->r, &b, tx.u.s, tx.n);
                }
                dput(s, &n, "content", ob_take(s->r, &b));
                ob_free(&b);
            }
        }
        l_push(s->r, o, n);
    }
    return o;
}

/* the request: {"messages", "thinking_mode", "drop_thinking", "add_default_bos_token", "reasoning_effort", "tools"} */
static vlist *ds_messages(nst *s, const val *req)
{
    val *mv = dget(req, "messages");
    if (!mv || mv->t != VT_LIST) UNSUP("deepseek: messages must be a list");
    vlist *m = mv->u.l;
    val *tools = dget(req, "tools");
    if (tools && py_truth(tools)) {                             /* the repo tests' convention: on the system message */
        vlist *n = l_new(s->r, m->n + 2);
        val first;
        int sys = 0;
        if (m->n) { need_dict(s, &m->v[0]); val r0 = get(s, &m->v[0], "role"); sys = is_s(&r0, "system"); }
        if (sys) first = dcopy(s, &m->v[0], NULL);
        else {
            first = v_dict(d_new(s->r, 3));
            dput(s, &first, "role", v_cstr("system"));
            dput(s, &first, "content", estr());
        }
        dput(s, &first, "tools", *tools);
        l_push(s->r, n, first);
        for (uint32_t i = sys ? 1u : 0u; i < m->n; i++) l_push(s->r, n, m->v[i]);
        m = n;
    }
    val *ctx = dget(req, "context");
    if (ctx && py_truth(ctx)) UNSUP("deepseek: context");
    val *mode = dget(req, "thinking_mode");
    if (!mode) UNSUP("deepseek: the request needs thinking_mode (\"chat\" or \"thinking\")");
    s->mode_ok = is_s(mode, "chat") || is_s(mode, "thinking");
    s->thinking = is_s(mode, "thinking");
    return m;
}
static int req_flag(const val *req, const char *k, int dflt)
{
    val *v = dget(req, k);
    return v ? py_truth(v) : dflt;
}

static void ds_encode(nst *s, const val *req)
{
    vlist *m = ds_messages(s, req);
    for (uint32_t i = 0; i < m->n; i++) need_dict(s, &m->v[i]);
    int drop = req_flag(req, "drop_thinking", 1);
    if (req_flag(req, "add_default_bos_token", 1)) put(s, BOS);
    if (s->kind == TOKS_CHAT_DSV32) {
        vlist *full = s->thinking && drop ? v32_drop(s, m) : m;
        for (uint32_t i = 0; i < m->n; i++) v32_message(s, i, full);
        return;
    }
    val *e = dget(req, "reasoning_effort");
    s->effort = e ? *e : v_none();
    vlist *full;
    if (s->kind == TOKS_CHAT_DSV41) {
        for (uint32_t i = 0; i < m->n; i++) v41_validate(s, &m->v[i]);
        full = v41_merge(s, m);
        v4_sort(s, full);
        full = v41_images(s, full);
    } else {
        full = v4_merge(s, m);
        v4_sort(s, full);
    }
    int eff = drop;
    for (uint32_t i = 0; i < full->n; i++) { val t = get(s, &full->v[i], "tools"); if (py_truth(&t)) eff = 0; }
    if (s->thinking && eff) full = v4_drop(s, full);
    s->drop = eff;
    for (uint32_t i = 0; i < full->n; i++) v4_message(s, i, full);
}

/* ---- kimi k3 ------------------------------------------------------------------------------------------------ */
#define K_OPEN  "<|open|>"
#define K_CLOSE "<|close|>"
#define K_SEP   "<|sep|>"
#define K_EOM   "<|end_of_msg|>"
#define K_IMAGE "<|kimi_image_placeholder|>"

static void seg(nst *s, const void *p, size_t n, int special)
{
    if (!n) return;
    uint64_t e = (uint64_t)s->o->n << 1 | (uint64_t)(special != 0);
    ob_put(s->r, s->segs, &e, sizeof e);
    ob_put(s->r, s->o, p, n);
}
static void segz(nst *s, const char *z, int special) { seg(s, z, strlen(z), special); }
static void segv(nst *s, const val *v, int special)
{
    val t = v->t == VT_UNDEF ? v_none() : *v;
    t = py_to_str(s->r, &t);
    seg(s, t.u.s, t.n, special);
}
static val next_prompt(nst *s)
{
    if (!s->img) return v_cstr(K_IMAGE);
    if (s->img_i >= s->img->n) FAIL("ValueError: More image placeholders than image prompts.");
    return s->img->v[s->img_i++];
}
static void append_text(nst *s, const val *text)                     /* _append_text */
{
    val t = text->t == VT_UNDEF ? v_none() : *text;
    t = py_to_str(s->r, &t);
    if (!t.n) return;
    const size_t pn = sizeof K_IMAGE - 1;
    const uint8_t *p = t.u.s, *e = t.u.s + t.n;
    if (!s->img) { seg(s, p, t.n, 0); return; }
    for (;;) {
        const uint8_t *h = NULL;
        for (const uint8_t *q = p; (size_t)(e - q) >= pn; q++) if (!memcmp(q, K_IMAGE, pn)) { h = q; break; }
        if (!h) { seg(s, p, (size_t)(e - p), 0); return; }
        seg(s, p, (size_t)(h - p), 0);
        val pr = next_prompt(s);
        segv(s, &pr, 1);
        p = h + pn;
    }
}
static void attr_esc(nst *s, const val *v)                           /* str(v).replace("&", ...).replace('"', ...) */
{
    val t = v->t == VT_UNDEF ? v_none() : *v;
    t = py_to_str(s->r, &t);
    outbuf b = OB_TEMP;
    for (uint32_t i = 0; i < t.n; i++) {
        if (t.u.s[i] == '&') ob_put(s->r, &b, "&amp;", 5);
        else if (t.u.s[i] == '"') ob_put(s->r, &b, "&quot;", 6);
        else ob_put(s->r, &b, &t.u.s[i], 1);
    }
    val x = ob_take(s->r, &b);
    ob_free(&b);
    seg(s, x.u.s, x.n, 0);
}
typedef struct kattr { const char *k; val v; } kattr;
static void open_tag(nst *s, const char *tag, const kattr *a, int na)
{
    segz(s, K_OPEN, 1);
    segz(s, tag, 0);
    for (int i = 0; i < na; i++) {
        outbuf b = OB_TEMP;
        ob_put(s->r, &b, " ", 1);
        ob_put(s->r, &b, a[i].k, strlen(a[i].k));
        val x = ob_take(s->r, &b);
        ob_free(&b);
        seg(s, x.u.s, x.n, 0);
        segz(s, "=\"", 0);
        attr_esc(s, &a[i].v);
        segz(s, "\"", 0);
    }
    segz(s, K_SEP, 1);
}
static void close_tag(nst *s, const char *tag) { segz(s, K_CLOSE, 1); segz(s, tag, 0); segz(s, K_SEP, 1); }

static val deep_sort(nst *s, const val *v)
{
    if (v->t == VT_DICT) {
        uint32_t n = v->u.d->n;
        uint32_t *o = ar_alloc(&s->r->ar, (n + 1) * sizeof *o);
        for (uint32_t i = 0; i < n; i++) o[i] = i;
        for (uint32_t i = 1; i < n; i++) {
            uint32_t x = o[i], j = i;
            while (j > 0 && py_cmp(s->r, &v->u.d->k[o[j - 1]], &v->u.d->k[x], 0) > 0) { o[j] = o[j - 1]; j--; }
            o[j] = x;
        }
        vdict *d = d_new(s->r, n + 1);
        for (uint32_t i = 0; i < n; i++) d_set(s->r, d, v->u.d->k[o[i]], deep_sort(s, &v->u.d->v[o[i]]));
        return v_dict(d);
    }
    if (v->t == VT_LIST) {
        vlist *l = l_new(s->r, v->u.l->n + 1);
        for (uint32_t i = 0; i < v->u.l->n; i++) l_push(s->r, l, deep_sort(s, &v->u.l->v[i]));
        return v_list(l);
    }
    return *v;
}
static val json_text(nst *s, const val *v, int compact)
{
    outbuf b = OB_TEMP;
    py_json(s->r, &b, v, 0, NULL, compact ? "," : ", ", compact ? ":" : ": ", 0, 0, 0);
    val x = ob_take(s->r, &b);
    ob_free(&b);
    return x;
}
static const char *xtml_type(const val *v)
{
    switch (v->t) {
    case VT_BOOL: return "boolean";
    case VT_NONE: return "null";
    case VT_INT: case VT_FLOAT: case VT_BIGINT: return "number";
    case VT_STR: return "string";
    case VT_DICT: return "object";
    default: return "array";
    }
}
static val triple(nst *s, val k, const char *type, val text)
{
    vlist *l = l_new(s->r, 3);
    l_push(s->r, l, k);
    l_push(s->r, l, v_cstr(type));
    l_push(s->r, l, text);
    return v_tuple(l);
}
static int kws(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
/* _parse_arguments_object: 0 and *out the triples, or -1 (python's ValueError: the raw <json> block) */
static int parse_args_obj(nst *s, const val *str, vlist **out)
{
    const uint8_t *p = str->u.s;
    uint64_t n = str->n, i = 0, used;
    while (i < n && kws(p[i])) i++;
    if (i >= n || p[i] != '{') return -1;
    i++;
    while (i < n && kws(p[i])) i++;
    vlist *l = l_new(s->r, 4);
    *out = l;
    if (i >= n) return -1;
    if (p[i] == '}') return 0;
    for (;;) {
        val k, v;
        int rc = json_scan(s->r, p + i, n - i, 1, &k, &used);
        if (rc == TOKS_E_UNSUPPORTED) UNSUP("tool call arguments with a lone surrogate or nesting beyond 512");
        if (rc != 0) return -1;
        i += used;
        if (k.t != VT_STR) return -1;
        while (i < n && kws(p[i])) i++;
        if (i >= n || p[i] != ':') return -1;
        i++;
        while (i < n && kws(p[i])) i++;
        uint64_t vs = i;
        rc = json_scan(s->r, p + i, n - i, 1, &v, &used);
        if (rc == TOKS_E_UNSUPPORTED) UNSUP("tool call arguments with a lone surrogate or nesting beyond 512");
        if (rc != 0) return -1;
        i += used;
        l_push(s->r, l, triple(s, k, xtml_type(&v), v.t == VT_STR ? v : v_str(p + vs, i - vs)));
        while (i < n && kws(p[i])) i++;
        int c = i < n ? p[i++] : -1;
        while (i < n && kws(p[i])) i++;
        if (c == '}') return 0;
        if (c != ',') return -1;
    }
}
/* normalize_tool_arguments: the triples, *block the raw json block (VT_UNDEF: None) */
static val norm_args(nst *s, const val *a, val *block)
{
    *block = v_undef();
    vlist *l = l_new(s->r, 4);
    if (a->t == VT_NONE) return v_list(l);
    if (a->t == VT_DICT) {
        for (uint32_t i = 0; i < a->u.d->n; i++) {
            const val *v = &a->u.d->v[i];
            l_push(s->r, l, triple(s, py_to_str(s->r, &a->u.d->k[i]), xtml_type(v), v->t == VT_STR ? *v : json_text(s, v, 0)));
        }
        return v_list(l);
    }
    if (a->t == VT_STR) {
        if (!a->n) return v_list(l);
        if (parse_args_obj(s, a, &l) == 0) return v_list(l);
        *block = *a;
        return v_list(l_new(s->r, 1));
    }
    FAIL("TypeError: Kimi K3 tool call arguments must be a dict or a JSON object string.");
}
static val norm_message(nst *s, const val *m)
{
    if (m->t != VT_DICT) return *m;
    val n = dcopy(s, m, NULL);
    val *tools = dget(&n, "tools");
    if (tools && tools->t != VT_NONE) *tools = deep_sort(s, tools);
    val *tcs = dget(&n, "tool_calls");
    if (!tcs || !py_truth(tcs)) return n;
    vlist *in = iter_list(s, tcs), *out = l_new(s->r, in->n + 1);
    for (uint32_t i = 0; i < in->n; i++) {
        const val *tc = &in->v[i];
        if (tc->t != VT_DICT) { l_push(s->r, out, *tc); continue; }
        val t = dcopy(s, tc, NULL);
        val *fn = dget(&t, "function");
        val *host = &t;
        if (fn && fn->t == VT_DICT) { *fn = dcopy(s, fn, NULL); host = fn; }
        val a = get(s, host, "arguments"), block;
        val args = norm_args(s, &a, &block);
        dput(s, host, "arguments", args);
        if (block.t == VT_UNDEF) *host = dcopy(s, host, "_xtml_json_block");
        else dput(s, host, "_xtml_json_block", block);
        l_push(s->r, out, t);
    }
    *dget(&n, "tool_calls") = v_list(out);
    return n;
}

/* normalize_xtml_tool_result_messages */
typedef struct cidx { val *key; int64_t *pos; val *name; uint32_t n; } cidx;
static cidx call_index(nst *s, const val *tcs)
{
    cidx c = {0};
    if (tcs->t != VT_LIST) return c;
    uint32_t n = tcs->u.l->n;
    c.key = ar_alloc(&s->r->ar, (n + 1) * sizeof(val));
    c.pos = ar_alloc(&s->r->ar, (n + 1) * sizeof(int64_t));
    c.name = ar_alloc(&s->r->ar, (n + 1) * sizeof(val));
    for (uint32_t i = 0; i < n; i++) {
        const val *tc = &tcs->u.l->v[i];
        if (tc->t != VT_DICT) continue;
        val id = get(s, tc, "id");
        if (id.t == VT_NONE) continue;
        val key = py_to_str(s->r, &id);
        int dup = 0;
        for (uint32_t j = 0; j < c.n; j++) if (py_eq(&c.key[j], &key)) dup = 1;
        if (dup) continue;
        val f = get(s, tc, "function");
        c.key[c.n] = key;
        c.pos[c.n] = i + 1;
        c.name[c.n++] = f.t == VT_DICT ? get(s, &f, "name") : get(s, tc, "name");
    }
    return c;
}
static vlist *k3_sort_results(nst *s, const vlist *m)
{
    vlist *o = l_new(s->r, m->n + 1);
    cidx cur = {0};
    uint32_t i = 0;
    while (i < m->n) {
        const val *msg = &m->v[i];
        val role = msg->t == VT_DICT ? get(s, msg, "role") : v_none();
        if (msg->t == VT_DICT && is_s(&role, "assistant")) {
            val tcs = get(s, msg, "tool_calls");
            cidx z = {0};
            cur = py_truth(&tcs) ? call_index(s, &tcs) : z;
            l_push(s->r, o, *msg);
            i++;
            continue;
        }
        if (msg->t != VT_DICT || !is_s(&role, "tool")) { l_push(s->r, o, *msg); i++; continue; }
        uint32_t st = i;
        int unresolved = 0;
        while (i < m->n && m->v[i].t == VT_DICT) {
            val r2 = get(s, &m->v[i], "role");
            if (!is_s(&r2, "tool")) break;
            i++;
        }
        uint32_t rn = i - st;
        int64_t *pos = ar_alloc(&s->r->ar, rn * sizeof *pos);
        val *nm = ar_alloc(&s->r->ar, rn * sizeof *nm);
        uint32_t *ord = ar_alloc(&s->r->ar, rn * sizeof *ord);
        for (uint32_t k = 0; k < rn; k++) {
            const val *tm = &m->v[st + k];
            val id = get_or(s, tm, "tool_call_id", get(s, tm, "id"));
            int hit = -1;
            if (id.t != VT_NONE) {
                val key = py_to_str(s->r, &id);
                for (uint32_t j = 0; j < cur.n; j++) if (py_eq(&cur.key[j], &key)) { hit = (int)j; break; }
            }
            if (hit < 0) unresolved = 1;
            else { pos[k] = cur.pos[hit]; nm[k] = cur.name[hit]; }
            ord[k] = k;
        }
        if (unresolved) {
            for (uint32_t k = 0; k < rn; k++) l_push(s->r, o, m->v[st + k]);
            continue;
        }
        for (uint32_t a = 1; a < rn; a++) {                     /* by (position, offset): stable on position */
            uint32_t x = ord[a], b = a;
            while (b > 0 && pos[ord[b - 1]] > pos[x]) { ord[b] = ord[b - 1]; b--; }
            ord[b] = x;
        }
        for (uint32_t k = 0; k < rn; k++) {
            const val *tm = &m->v[st + ord[k]];
            if (nm[ord[k]].t == VT_NONE) { l_push(s->r, o, *tm); continue; }
            val c = dcopy(s, tm, NULL);
            dput(s, &c, "tool", nm[ord[k]]);
            if (has(&c, "name")) dput(s, &c, "name", nm[ord[k]]);
            l_push(s->r, o, c);
        }
    }
    return o;
}

static void content_segs(nst *s, const val *msg)
{
    val c = get(s, msg, "content");
    if (c.t == VT_STR) { append_text(s, &c); return; }
    if (c.t == VT_NONE) return;
    vlist *parts = iter_list(s, &c);
    /* _render_content_segments: each part is a separate BPE and placeholder-matching boundary. */
    for (uint32_t i = 0; i < parts->n; i++) {
        val ty = item(s, &parts->v[i], "type");
        if (is_s(&ty, "image") || is_s(&ty, "image_url")) { val pr = next_prompt(s); segv(s, &pr, 1); }
        else { val t = item(s, &parts->v[i], "text"); append_text(s, &t); }
    }
}
static void end_msg(nst *s) { close_tag(s, "message"); segz(s, K_EOM, 1); }
static void internal_msg(nst *s, const char *type, const char *body, const val *tail, const char *tail2)
{
    kattr a[2] = {{"role", v_cstr("system")}, {"type", v_cstr(type)}};
    open_tag(s, "message", a, 2);
    outbuf b = OB_TEMP;
    ob_put(s->r, &b, body, strlen(body));
    if (tail) py_str(s->r, &b, tail);
    if (tail2) ob_put(s->r, &b, tail2, strlen(tail2));
    val x = ob_take(s->r, &b);
    ob_free(&b);
    seg(s, x.u.s, x.n, 0);
    end_msg(s);
}
static void tool_declare(nst *s, const val *tools, int dynamic)
{
    val j = json_text(s, tools, 1);
    internal_msg(s, "tool-declare", dynamic
        ? "## New Tools Available\nThe system dynamically extends the toolset via lazy-loading.\nYou have access to all "
          "existing and extended tools.\nHere are the specs for the extended tools.\n\n```json\n"
        : "# Tools\nHere are the available tools, described in JSONSchema.\n\n```json\n", &j, "\n```");
}
static void assistant_segs(nst *s, const val *msg)
{
    if (s->thinking) {
        val rc = get(s, msg, "reasoning_content");
        if (!py_truth(&rc)) rc = get(s, msg, "reasoning");
        open_tag(s, "think", NULL, 0);
        if (rc.t != VT_NONE) { val t = py_to_str(s->r, &rc); if (t.n) append_text(s, &rc); }
        close_tag(s, "think");
    }
    open_tag(s, "response", NULL, 0);
    content_segs(s, msg);
    close_tag(s, "response");
    val tcs = get(s, msg, "tool_calls");
    if (!py_truth(&tcs)) return;
    open_tag(s, "tools", NULL, 0);
    vlist *tl = iter_list(s, &tcs);
    for (uint32_t i = 0; i < tl->n; i++) {
        const val *tc = &tl->v[i];
        val fn = get_or(s, tc, "function", *tc);
        kattr a[2] = {{"tool", item(s, &fn, "name")}, {"index", v_int(i + 1)}};
        open_tag(s, "call", a, 2);
        val args = get_or(s, &fn, "arguments", v_list(l_new(s->r, 1)));
        val block = get(s, &fn, "_xtml_json_block");
        if (block.t != VT_NONE) {
            kattr t[1] = {{"type", v_cstr("object")}};
            open_tag(s, "json", t, 1);
            append_text(s, &block);
            close_tag(s, "json");
        } else {
            vlist *al = iter_list(s, &args);
            for (uint32_t j = 0; j < al->n; j++) {
                const val *tr = &al->v[j];
                kattr t[2] = {{"key", tr->u.l->v[0]}, {"type", tr->u.l->v[1]}};
                open_tag(s, "argument", t, 2);
                append_text(s, &tr->u.l->v[2]);
                close_tag(s, "argument");
            }
        }
        close_tag(s, "call");
    }
    close_tag(s, "tools");
}
static val response_schema(nst *s, const val *rf)                    /* extract_response_schema */
{
    if (rf->t == VT_NONE) return v_none();
    val js = rf->t == VT_DICT ? get(s, rf, "json_schema") : v_none();
    if (js.t == VT_NONE) return v_none();
    if (js.t == VT_DICT) {
        val *a = dget(&js, "schema");
        if (a) return *a;
        val *b = dget(&js, "json_schema");
        return b ? *b : js;
    }
    return js;
}

/* the request: {"messages", "tools", "add_generation_prompt", "thinking", "thinking_effort", "tool_choice",
 * "response_format", "response_schema", "image_prompts"}: apply_chat_template's arguments */
static void k3_encode(nst *s, const val *req)
{
    val *mv = dget(req, "messages");
    if (!mv || mv->t != VT_LIST) UNSUP("kimi-k3: messages must be a list");
    if (mv->u.l->n && mv->u.l->v[0].t == VT_LIST) UNSUP("kimi-k3: a batch of conversations");
    val *ip = dget(req, "image_prompts");
    if (ip && ip->t != VT_NONE) {
        if (ip->t != VT_LIST) UNSUP("kimi-k3: image_prompts must be a list");
        s->img = ip->u.l;
    }
    s->thinking = req_flag(req, "thinking", 1);
    int gen = req_flag(req, "add_generation_prompt", 1);
    vlist *m = k3_sort_results(s, mv->u.l);
    vlist *nm = l_new(s->r, m->n + 1);
    for (uint32_t i = 0; i < m->n; i++) l_push(s->r, nm, norm_message(s, &m->v[i]));
    m = nm;
    val tools = dget(req, "tools") ? deep_sort(s, dget(req, "tools")) : v_none();
    val rf = dget(req, "response_format") ? *dget(req, "response_format") : v_none();
    val schema = v_none();
    if (dget(req, "response_schema")) schema = *dget(req, "response_schema");
    else schema = response_schema(s, &rf);
    if (schema.t != VT_NONE) schema = deep_sort(s, &schema);
    if (py_truth(&tools)) tool_declare(s, &tools, 0);
    val effort = dget(req, "thinking_effort") ? *dget(req, "thinking_effort") : v_cstr("max");
    if (s->thinking && effort.t != VT_NONE) {
        if (!hashable(&effort)) FAIL("TypeError: unhashable type: '%s'", py_type(&effort));
        if (!(is_s(&effort, "low") || is_s(&effort, "high") || is_s(&effort, "max")))
            FAIL("AssertionError: Unsupported thinking_effort");
        internal_msg(s, "thinking-effort", "`thinking_effort` guides on how much to think in your thinking channel "
            "(not including the response channel), supported values include `low`, `medium`, `high`, and `max`.\n"
            "Now the system is invoked with `thinking_effort=", &effort, "`.");
    }
    val tool_calls = v_undef();                                 /* python's None before any assistant */
    int64_t tool_index = 0;
    for (uint32_t i = 0; i < m->n; i++) {
        const val *msg = &m->v[i];
        if (msg->t != VT_DICT) FAIL("ValueError: Kimi K3 messages must be dicts, got %s", py_type(msg));
        val role = get(s, msg, "role"), mtools = get(s, msg, "tools");
        if (is_s(&role, "user") || (is_s(&role, "system") && !py_truth(&mtools))) {
            kattr a[2] = {{"role", role}, {"name", v_none()}};
            val nmv = get(s, msg, "name");
            int na = 1;
            if (py_truth(&nmv)) { a[1].v = nmv; na = 2; }
            open_tag(s, "message", a, na);
            content_segs(s, msg);
            end_msg(s);
        } else if (is_s(&role, "system")) {
            val t = item(s, msg, "tools");
            tool_declare(s, &t, 1);
        } else if (is_s(&role, "tool")) {
            tool_index++;
            val tn = get_or(s, msg, "tool", get(s, msg, "name"));
            if (tn.t == VT_NONE && tool_calls.t != VT_UNDEF && tool_calls.t != VT_NONE
                && tool_index <= py_len(s, &tool_calls)) {
                if (tool_calls.t != VT_LIST) UNSUP("kimi-k3: tool_calls that are not a list");
                val tc = tool_calls.u.l->v[tool_index - 1];
                val fn = get_or(s, &tc, "function", tc);
                tn = item(s, &fn, "name");
            }
            if (tn.t == VT_NONE) FAIL("ValueError: Kimi K3 tool messages need a resolvable tool name");
            kattr a[3] = {{"role", v_cstr("tool")}, {"tool", tn}, {"index", v_int(tool_index)}};
            open_tag(s, "message", a, 3);
            content_segs(s, msg);
            end_msg(s);
        } else if (is_s(&role, "assistant")) {
            tool_calls = get(s, msg, "tool_calls");
            tool_index = 0;
            kattr a[2] = {{"role", v_cstr("assistant")}, {"name", v_none()}};
            val nmv = get(s, msg, "name");
            int na = 1;
            if (py_truth(&nmv)) { a[1].v = nmv; na = 2; }
            open_tag(s, "message", a, na);
            assistant_segs(s, msg);
            end_msg(s);
        } else {
            FAIL("ValueError: Unknown message role at index %u.", i);
        }
    }
    val tc = dget(req, "tool_choice") ? *dget(req, "tool_choice") : v_none();
    if (is_s(&tc, "required"))
        internal_msg(s, "tool-choice", "The system is invoked with `tool_choice=required`.\nYou MUST call tools in the "
                                       "next message.", NULL, NULL);
    else if (is_s(&tc, "none"))
        internal_msg(s, "tool-choice", "The system is invoked with `tool_choice=none`.\nYou MUST NOT call any tools in "
                                       "the next message.", NULL, NULL);
    val rft = rf.t == VT_DICT ? get_or(s, &rf, "type", rf) : rf;
    if (is_s(&rft, "json_object"))
        internal_msg(s, "response-format", "The system is invoked with `response_format=json_object`.\nYour response "
            "must be raw JSON data without markdown code blocks (```json) or any additional formatting.", NULL, NULL);
    else if (is_s(&rft, "json_schema")) {
        val j = json_text(s, &schema, 1);
        internal_msg(s, "response-format", "The system is invoked with `response_format=json_schema`.\nYour response "
            "must be raw JSON data without markdown code blocks (```json) or any additional formatting.\nThe JSON "
            "data must match the following schema:\n```json\n", &j, "\n```");
    }
    if (gen) {
        kattr a[1] = {{"role", v_cstr("assistant")}};
        open_tag(s, "message", a, 1);
        open_tag(s, s->thinking ? "think" : "response", NULL, 0);
    }
    if (s->img && s->img_i != s->img->n) FAIL("ValueError: image prompt count != consumed placeholder count");
}

int64_t chat_native_render(const struct toks_chat *c, const uint8_t *req, uint64_t len, outbuf *out, outbuf *segs,
                           const toks_chat_images *images, toks_chat_err *err)
{
    rstate *r = calloc(1, sizeof *r);
    if (!r) return TOKS_E_NOMEM;
    r->err = err;
    r->ar.oom = r_oom;
    r->ar.oom_ctx = r;
    r->chat = c;
    r->out = out;
    volatile int64_t rc = 0;                                    /* volatile: set again after a longjmp (gcc -Wclobbered) */
    int jr = CH_SETJMP(r->jb);
    if (jr) {
        rc = -(int64_t)jr;
        goto done;
    }
    val reqv;
    int64_t jrc = json_to_val(r, req, len, &reqv);
    if (jrc == 0 && reqv.t != VT_DICT) jrc = TOKS_E_FORMAT;
    if (jrc != 0) {                                             /* UNSUPPORTED: valid json toks refuses */
        if (err) {
            err->code = jrc;
            snprintf(err->msg, sizeof err->msg, jrc == TOKS_E_UNSUPPORTED ?
                     "unsupported request: json nested deeper than 512 or a lone surrogate escape" :
                     "request is not a json object");
        }
        rc = jrc;
        goto done;
    }
    if (images && c->native == TOKS_CHAT_KIMI_K3) {
        if (has(&reqv, "image_prompts")) r_fail(r, TOKS_E_ARG, 0, "two sources of image prompts");
        d_set(r, reqv.u.d, v_cstr("image_prompts"), v_list(chat_image_prompts(r, images)));
    }
    nst s = {r, out, segs, c->native, 0, 0, 0, {0}, NULL, 0};
    if (c->native == TOKS_CHAT_KIMI_K3) k3_encode(&s, &reqv);
    else {
        ds_encode(&s, &reqv);
        if (images) chat_expand_images(r, images);
    }
done:
    ar_free(&r->ar);
    free(r);
    return rc;
}
