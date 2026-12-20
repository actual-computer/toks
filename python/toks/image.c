/* SPDX-License-Identifier: Apache-2.0 */
/* toks.image: the wheel's independent libtoks_img binding. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "toks_img.h"

typedef struct {
    PyObject_HEAD
    toks_img_ctx *ctx;
} Processor;

static PyObject *image_error(int64_t rc, const char *detail)
{
    if (rc == TOKS_IMG_E_NOMEM) { return PyErr_NoMemory(); }
    PyObject *exc = rc == TOKS_IMG_E_OPEN ? PyExc_OSError :
                    rc == TOKS_IMG_E_NOCODEC ? PyExc_RuntimeError : PyExc_ValueError;
    PyErr_SetString(exc, detail && *detail ? detail : toks_img_strerror(rc));
    return NULL;
}

static void dealloc(Processor *self)
{
    toks_img_unload(self->ctx);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

/* The path as the bytes the C library opens: the filesystem encoding; on Windows the ANSI code page, which is what
 * the library's CreateFileA reads (FSConverter gives UTF-8 there, and a non-ASCII path would name another file). A
 * path the code page cannot spell raises UnicodeEncodeError. */
static int path_bytes(PyObject *path, PyObject **fs)
{
#if defined(_WIN32)
    PyObject *s = PyOS_FSPath(path);
    if (s != NULL && PyBytes_Check(s)) { Py_SETREF(s, PyUnicode_DecodeFSDefault(PyBytes_AS_STRING(s))); }
    *fs = s != NULL ? PyUnicode_AsMBCSString(s) : NULL;
    Py_XDECREF(s);
    if (*fs != NULL && strlen(PyBytes_AS_STRING(*fs)) != (size_t)PyBytes_GET_SIZE(*fs)) {
        Py_CLEAR(*fs);
        PyErr_SetString(PyExc_ValueError, "embedded null byte");
    }
    return *fs != NULL;
#else
    return PyUnicode_FSConverter(path, fs);
#endif
}

static PyObject *from_file(PyTypeObject *cls, PyObject *path)
{
    PyObject *fs = NULL;
    if (!path_bytes(path, &fs)) { return NULL; }
    const char *name = PyBytes_AS_STRING(fs);
    toks_img_ctx *ctx = NULL;
    toks_img_diag diag = {0};
    toks_img_load_opts opts = {.size = sizeof(opts), .diag = &diag};
    int64_t rc;
    Py_BEGIN_ALLOW_THREADS
    rc = toks_img_load(&ctx, name, &opts);
    Py_END_ALLOW_THREADS
    Py_DECREF(fs);
    if (rc < 0) { return image_error(rc, diag.what); }
    Processor *self = (Processor *)cls->tp_alloc(cls, 0);
    if (!self) { toks_img_unload(ctx); return NULL; }
    self->ctx = ctx;
    return (PyObject *)self;
}

/* Shapes follow include/toks_img.h. A padded tensor includes the unused rows too. */
static PyObject *shape(const toks_img_geo *g)
{
    Py_ssize_t p = g->patch_size, n = (Py_ssize_t)g->n_patches, elems = (Py_ssize_t)g->tensor_elems;
    switch (g->layout) {
    case TOKS_IMG_LAYOUT_CHW:
        return Py_BuildValue("(iII)", 3, g->padded_h, g->padded_w);
    case TOKS_IMG_LAYOUT_PATCH_CHW:
        return Py_BuildValue("(ninn)", n, 3, p, p);
    case TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW:
        if (n > 0) { return Py_BuildValue("(nn)", n, elems / n); }
        break;
    case TOKS_IMG_LAYOUT_PATCH_HWC_PAD:
        if (p > 0) { return Py_BuildValue("(nn)", elems / (3*p*p), 3*p*p); }
        break;
    }
    return image_error(TOKS_IMG_E_UNSUPPORTED, NULL);
}

static PyObject *process(Processor *self, PyObject *data, int encode)
{
    /* Immutable input stays valid while the GIL is released. Inspect sizes the output without decoding. */
    if (!PyBytes_Check(data)) { return PyErr_Format(PyExc_TypeError, "expected encoded image bytes"); }
    const char *src = PyBytes_AS_STRING(data);
    uint64_t len = (uint64_t)PyBytes_GET_SIZE(data);
    toks_img_geo g;
    int64_t rc = toks_img_inspect(self->ctx, src, len, NULL, &g);
    if (rc < 0) { return image_error(rc, NULL); }
    if (g.tensor_elems > PY_SSIZE_T_MAX / sizeof(float)) { return PyErr_NoMemory(); }
    if (!encode) {
        return Py_BuildValue("{s:(II),s:(III),s:K,s:N}", "size", g.src_w, g.src_h,
                             "grid_thw", g.grid_t, g.grid_h, g.grid_w,
                             "n_tokens", (unsigned long long)g.n_tokens, "shape", shape(&g));
    }

    uint64_t count = g.tensor_elems;
    PyObject *buf = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * sizeof(float)));
    if (!buf) { return NULL; }
    float *out = (float *)PyBytes_AS_STRING(buf);
    Py_BEGIN_ALLOW_THREADS
    rc = toks_img_encode_f32(self->ctx, src, len, out, count, &g);
    Py_END_ALLOW_THREADS
    if (rc < 0 || (uint64_t)rc != count) {
        Py_DECREF(buf);
        return image_error(rc < 0 ? rc : TOKS_IMG_E_FORMAT, NULL);
    }
    /* The view owns the bytes, not the processor. No second tensor allocation or copy. */
    PyObject *view = PyMemoryView_FromObject(buf);
    Py_DECREF(buf);
    if (!view) { return NULL; }
    PyObject *dims = shape(&g);
    PyObject *result = dims ? PyObject_CallMethod(view, "cast", "sO", "f", dims) : NULL;
    Py_XDECREF(dims);
    Py_DECREF(view);
    return result;
}

static PyObject *inspect(Processor *self, PyObject *data) { return process(self, data, 0); }
static PyObject *encode(Processor *self, PyObject *data) { return process(self, data, 1); }

static PyMethodDef methods[] = {
    {"from_file", (PyCFunction)from_file, METH_CLASS | METH_O, "Load a processor config file or model directory."},
    {"inspect", (PyCFunction)inspect, METH_O, "Read size, grid_thw, n_tokens and tensor shape without decoding pixels."},
    {"encode", (PyCFunction)encode, METH_O, "Encode image bytes as a shaped, read-only float32 memoryview."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject ProcessorType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "toks.image.ImageProcessor",
    .tp_basicsize = sizeof(Processor),
    .tp_dealloc = (destructor)dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .tp_doc = "Read-only image processor. Construct with ImageProcessor.from_file(path).",
    .tp_methods = methods,
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "toks.image", NULL, -1};

PyMODINIT_FUNC PyInit_image(void)
{
    if (PyType_Ready(&ProcessorType) < 0) { return NULL; }
    PyObject *m = PyModule_Create(&module);
    if (!m) { return NULL; }
    if (PyModule_AddObjectRef(m, "ImageProcessor", (PyObject *)&ProcessorType) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
