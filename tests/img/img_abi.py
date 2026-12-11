"""ctypes bindings shared by the image tests and benchmarks."""
import ctypes


class ToksImgDiag(ctypes.Structure):
    _fields_ = [("code", ctypes.c_int64), ("what", ctypes.c_char * 248)]


class ToksImgLoadOpts(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32), ("tier", ctypes.c_uint32),
        ("flags", ctypes.c_uint32), ("rsv", ctypes.c_uint32),
        ("diag", ctypes.POINTER(ToksImgDiag)),
    ]


class ToksImgInfo(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32), ("abi_major", ctypes.c_uint32), ("abi_minor", ctypes.c_uint32),
        ("family", ctypes.c_uint32), ("layout", ctypes.c_uint32), ("resample", ctypes.c_uint32),
        ("tier", ctypes.c_uint32), ("codecs", ctypes.c_uint32),
        ("patch_size", ctypes.c_uint32), ("merge_size", ctypes.c_uint32),
        ("temporal_patch_size", ctypes.c_uint32), ("max_patches", ctypes.c_uint32),
        ("max_side", ctypes.c_uint32), ("fixed_tokens", ctypes.c_uint32),
        ("bg_pattern", ctypes.c_uint32), ("bg_stage", ctypes.c_uint32),
        ("bg_square", ctypes.c_uint32), ("bg_top_left", ctypes.c_uint32),
        ("bg_white", ctypes.c_uint32), ("bg_gray", ctypes.c_uint32),
        ("cpu_features", ctypes.c_uint64),
        ("image_mean", ctypes.c_float * 3), ("image_std", ctypes.c_float * 3),
    ]


class ToksImgHead(ctypes.Structure):
    _fields_ = [("format", ctypes.c_uint32), ("width", ctypes.c_uint32),
                ("height", ctypes.c_uint32), ("rsv", ctypes.c_uint32)]


class ToksImgGeo(ctypes.Structure):
    _fields_ = [
        ("src_w", ctypes.c_uint32), ("src_h", ctypes.c_uint32),
        ("resized_w", ctypes.c_uint32), ("resized_h", ctypes.c_uint32),
        ("pad_right", ctypes.c_uint32), ("pad_bottom", ctypes.c_uint32),
        ("padded_w", ctypes.c_uint32), ("padded_h", ctypes.c_uint32),
        ("grid_t", ctypes.c_uint32), ("grid_h", ctypes.c_uint32), ("grid_w", ctypes.c_uint32),
        ("token_h", ctypes.c_uint32), ("token_w", ctypes.c_uint32),
        ("patch_size", ctypes.c_uint32), ("layout", ctypes.c_uint32), ("n_tiles", ctypes.c_uint32),
        ("n_patches", ctypes.c_uint64), ("n_tokens", ctypes.c_uint64),
        ("rgb_bytes", ctypes.c_uint64), ("tensor_elems", ctypes.c_uint64),
    ]


class ToksImgRaw(ctypes.Structure):
    _fields_ = [
        ("w", ctypes.c_uint32), ("h", ctypes.c_uint32), ("mode", ctypes.c_uint32),
        ("has_trns", ctypes.c_uint32), ("trns_v", ctypes.c_uint32), ("pcore", ctypes.c_uint32),
        ("format", ctypes.c_uint32), ("rsv", ctypes.c_uint32),
        ("pix", ctypes.POINTER(ctypes.c_uint8)), ("pal", ctypes.c_uint8 * 1024),
    ]


def bind_lib(path):
    lib = ctypes.CDLL(path)
    p = ctypes.POINTER
    vp, u32, u64, i64, cp = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int64, ctypes.c_char_p
    sigs = {
        "toks_img_load": ([p(vp), cp, p(ToksImgLoadOpts)], i64),
        "toks_img_load_mem": ([p(vp), vp, u64, p(ToksImgLoadOpts)], i64),
        "toks_img_unload": ([vp], None),
        "toks_img_get_info": ([vp, p(ToksImgInfo)], i64),
        "toks_img_sniff": ([vp, u64, p(ToksImgHead)], i64),
        "toks_img_geometry": ([vp, u32, u32, p(ToksImgGeo)], i64),
        "toks_img_decode": ([vp, vp, u64, p(ToksImgRaw)], i64),
        "toks_img_raw_free": ([p(ToksImgRaw)], None),
        "toks_img_encode_rgb": ([vp, vp, u64, vp, u64, p(ToksImgGeo)], i64),
        "toks_img_encode_f32": ([vp, vp, u64, vp, u64, p(ToksImgGeo)], i64),
        "toks_img_encode_bf16": ([vp, vp, u64, vp, u64, p(ToksImgGeo)], i64),
        "toks_img_pos_ids": ([vp, p(ToksImgGeo), p(ctypes.c_int32), u64], i64),
    }
    for fn, (at, rt) in sigs.items():
        f = getattr(lib, fn)
        f.argtypes, f.restype = at, rt
    return lib


def load_ctx_pair(lib, src, is_mem=False):
    diag = ToksImgDiag()
    ca, cs = ctypes.c_void_p(), ctypes.c_void_p()
    oa = ToksImgLoadOpts(ctypes.sizeof(ToksImgLoadOpts), 0, 0, 0, ctypes.pointer(diag))
    os_ = ToksImgLoadOpts(ctypes.sizeof(ToksImgLoadOpts), 1, 0, 0, ctypes.pointer(diag))
    if is_mem:
        raw = src.encode() if isinstance(src, str) else src
        assert lib.toks_img_load_mem(ctypes.byref(ca), raw, len(raw), ctypes.byref(oa)) == 0, diag.what
        assert lib.toks_img_load_mem(ctypes.byref(cs), raw, len(raw), ctypes.byref(os_)) == 0, diag.what
    else:
        b = src.encode()
        assert lib.toks_img_load(ctypes.byref(ca), b, ctypes.byref(oa)) == 0, diag.what
        assert lib.toks_img_load(ctypes.byref(cs), b, ctypes.byref(os_)) == 0, diag.what
    info = ToksImgInfo()
    info.size = ctypes.sizeof(ToksImgInfo)
    assert lib.toks_img_get_info(ca, ctypes.byref(info)) == 0
    return ca, cs, info
