//! Criterion benchmarks for `cit-lua` across compilation latency, Tier-A unboxed native
//! buffer transforms, Tier-B ISO Lua 5.4 language kernels (arithmetic, tables, closures,
//! metatables, coroutines, patterns, `string.pack`), binary stream codecs (`bw_*`, `w_*`),
//! and compositional language/grammar intrinsics (`cit.lex`, `cit.extract_idents`,
//! `cit.grammar_expand`).

use std::hint::black_box;

use cit_lua::lua::{
    compile_lua, compile_lua_tier_a_only, compile_lua_tier_b_only, compile_lua_uncached,
};
use criterion::{criterion_group, criterion_main, Criterion};

const MAX_OUT_BYTES: usize = 65_536;
const BENCH_FUEL: u32 = 500_000;
const INITIAL_SEED: u64 = 0x517C_C1B7_2722_0A95;
const BUF_4K_LEN: usize = 4_096;

const TIER_A_HEADER_CRC_LUA: &str = r#"
return function(buf, max_size)
    local n = #buf
    if n < 16 then return buf end
    local tag = cit.u32_be(buf, 1)
    local body_crc = cit.crc32(string.sub(buf, 9, n))
    buf = cit.patch(buf, 5, cit.pack_u32_be(body_crc ~ tag))
    local pos = cit.rand_below(n - 8) + 9
    buf = cit.xor_u8(buf, pos, 0x5a)
    return buf
end
"#;

const TIER_A_SCAN_SPLICE_LUA: &str = r#"
return function(buf, max_size)
    local s, e = cit.find_balanced(buf, "(", ")", 1)
    if not s then return buf end
    local inner = string.sub(buf, s + 1, e - 1)
    buf = cit.splice(buf, s, e - s + 1, "(" .. inner .. " + 1)")
    return buf
end
"#;

const TIER_B_NUMERIC_SIEVE_LUA: &str = r#"
return function(buf, _max_size)
    local acc = #buf
    for i = 1, 1000 do
        acc = ((acc * 1103515245 + 12345) & 0x7fffffff) ~ (i * 2654435761 & 0x7fffffff)
    end
    return cit.pack_u32_le(acc & 0xffffffff)
end
"#;

const TIER_B_TABLE_CLOSURE_LUA: &str = r#"
local WEIGHTS = { 3, 7, 11, 13, 17, 19, 23, 29 }

local function make_scorer(bias)
    return function(x, w)
        return (x * w + bias) & 0xffff
    end
end

return function(buf, _max_size)
    local score = make_scorer(#buf)
    local items = {}
    for i = 1, 64 do
        items[i] = score(i, WEIGHTS[((i - 1) % #WEIGHTS) + 1])
    end
    local total = 0
    for i = 1, #items do
        total = total + items[i]
    end
    return tostring(total)
end
"#;

const TIER_B_CHUNK_BITSTREAM_LUA: &str = r#"
local MAGIC = "RIFF"
local FORM = "WEBP"
local TAG_VP8L = "VP8L"
local LEN_U32_LE = "u32_le"
local CRC_LE = "crc32_le"
local BIT_ORDER = "lsb"

return function(buf, _max_size)
    local bw = cit.bw_new(BIT_ORDER)
    cit.bw_write(bw, 0x2f, 8)
    cit.bw_write(bw, 63, 14)
    cit.bw_write(bw, 63, 14)
    cit.bw_write(bw, 1, 1)
    cit.bw_write(bw, 0, 3)
    for i = 1, 16 do
        local b = string.byte(buf, i) or i
        cit.bw_write(bw, b, 8)
    end
    cit.bw_align(bw)
    local bitstream = cit.bw_finish(bw)

    local w = cit.w_new()
    local outer = cit.w_begin_chunk(w, MAGIC, LEN_U32_LE)
    cit.w_bytes(w, FORM)
    local inner = cit.w_begin_chunk(w, TAG_VP8L, LEN_U32_LE)
    cit.w_bytes(w, bitstream)
    cit.w_end_chunk(w, inner, 2, CRC_LE)
    cit.w_end_chunk(w, outer, 0)
    return cit.w_finish(w)
end
"#;

const TIER_B_STRING_CONCAT_256_LUA: &str = r#"
local CHUNK = "0123456789abcdef"

return function(buf, _max_size)
    local s = buf
    for _ = 1, 256 do
        s = s .. CHUNK
    end
    return tostring(#s)
end
"#;

const TIER_B_GRAMMAR_LEX_LUA: &str = r#"
local KIND_INT = "int"
local SQL_RULES = {
    expr = {
        { w = 2, { "nt", "atom" } },
        { w = 3, "(", { "nt", "atom" }, " ", { "oneof", "+", "-", "*", "%" }, " ", { "nt", "expr" }, ")" },
        { w = 1, "COALESCE(", { "rep", 2, 3, ", ", { "nt", "atom" } }, ")" },
    },
    atom = {
        { w = 4, { "env", "cols", "c0" } },
        { w = 2, { "int", -64, 1024 } },
        { w = 1, { "boundary_int" } },
    },
}

return function(buf, _max_size)
    local ids = cit.extract_idents(buf, 2, 32, "--")
    local toks = cit.lex(buf, "--", 128)
    local nums = {}
    for i = 1, #toks do
        if toks[i].kind == KIND_INT then
            nums[#nums + 1] = toks[i]
        end
    end
    local target = cit.pick(nums)
    local replacement = cit.grammar_expand(SQL_RULES, "expr", 4, { cols = ids })
    if target then
        return cit.splice(buf, target.pos, target.end_pos - target.pos + 1, replacement)
    end
    return buf
end
"#;

fn make_binary_seed() -> Vec<u8> {
    let mut out = vec![0u8; BUF_4K_LEN];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (i.wrapping_mul(31).wrapping_add(17) & 0xff) as u8;
    }
    out
}

fn bench_compilation(c: &mut Criterion) {
    let mut group = c.benchmark_group("lua_compile");

    group.bench_function("cold_uncached_tier_a", |b| {
        b.iter(|| {
            let m = compile_lua_uncached(black_box(TIER_A_HEADER_CRC_LUA))
                .expect("Tier-A script must compile");
            black_box(m.code_len());
        });
    });

    group.bench_function("cold_uncached_tier_b_grammar", |b| {
        b.iter(|| {
            let m = compile_lua_uncached(black_box(TIER_B_GRAMMAR_LEX_LUA))
                .expect("Tier-B script must compile");
            black_box(m.code_len());
        });
    });

    let _warm = compile_lua(TIER_B_GRAMMAR_LEX_LUA).expect("warm compile cache");
    group.bench_function("warm_cache_hit", |b| {
        b.iter(|| {
            let m = compile_lua(black_box(TIER_B_GRAMMAR_LEX_LUA)).expect("cache hit");
            black_box(m.code_len());
        });
    });

    group.finish();
}

fn bench_tier_a_vs_tier_b(c: &mut Criterion) {
    let mut group = c.benchmark_group("lua_tier_a_vs_tier_b");
    let seed_4k = make_binary_seed();
    let expr_seed =
        b"SELECT total, rank FROM items WHERE (price * quantity + 42) > (discount + 7);".to_vec();

    let crc_a = compile_lua_tier_a_only(TIER_A_HEADER_CRC_LUA).expect("compile Tier-A crc");
    let crc_b = compile_lua_tier_b_only(TIER_A_HEADER_CRC_LUA).expect("compile Tier-B crc");
    let mut work = seed_4k.clone();
    let mut rng = INITIAL_SEED;

    group.bench_function("header_crc32_4k/tier_a_unboxed", |b| {
        b.iter(|| {
            work.copy_from_slice(&seed_4k);
            let out = crc_a
                .mutate_vec_in_place(&mut work, MAX_OUT_BYTES, &mut rng, BENCH_FUEL, &[])
                .expect("Tier-A execution");
            black_box(out);
        });
    });

    group.bench_function("header_crc32_4k/tier_b_general", |b| {
        b.iter(|| {
            work.copy_from_slice(&seed_4k);
            let out = crc_b
                .mutate_vec_in_place(&mut work, MAX_OUT_BYTES, &mut rng, BENCH_FUEL, &[])
                .expect("Tier-B execution");
            black_box(out);
        });
    });

    let scan_a = compile_lua_tier_a_only(TIER_A_SCAN_SPLICE_LUA).expect("compile Tier-A scan");
    let scan_b = compile_lua_tier_b_only(TIER_A_SCAN_SPLICE_LUA).expect("compile Tier-B scan");
    let mut swork = expr_seed.clone();

    group.bench_function("balanced_scan_splice/tier_a_unboxed", |b| {
        b.iter(|| {
            swork.clear();
            swork.extend_from_slice(&expr_seed);
            let out = scan_a
                .mutate_vec_in_place(&mut swork, MAX_OUT_BYTES, &mut rng, BENCH_FUEL, &[])
                .expect("Tier-A scan execution");
            black_box(out);
        });
    });

    group.bench_function("balanced_scan_splice/tier_b_general", |b| {
        b.iter(|| {
            swork.clear();
            swork.extend_from_slice(&expr_seed);
            let out = scan_b
                .mutate_vec_in_place(&mut swork, MAX_OUT_BYTES, &mut rng, BENCH_FUEL, &[])
                .expect("Tier-B scan execution");
            black_box(out);
        });
    });

    group.finish();
}

fn bench_language_and_codec_kernels(c: &mut Criterion) {
    let mut group = c.benchmark_group("lua_vm_and_codecs");
    let sql_seed = b"SELECT acct_id, balance, fee_rate FROM ledger WHERE (balance >= 100 AND status != 'closed') -- ignore_comment\nORDER BY balance DESC LIMIT 25;".to_vec();
    let mut work = Vec::with_capacity(512);
    let mut rng = INITIAL_SEED;

    let numeric = compile_lua_tier_b_only(TIER_B_NUMERIC_SIEVE_LUA).expect("compile numeric");
    group.bench_function("int64_loop_1000_iters", |b| {
        b.iter(|| {
            work.clear();
            work.extend_from_slice(b"seed1234");
            let out = numeric
                .mutate_vec_in_place(&mut work, MAX_OUT_BYTES, &mut rng, BENCH_FUEL, &[])
                .expect("numeric loop");
            black_box(out);
        });
    });

    let tbl_clo = compile_lua_tier_b_only(TIER_B_TABLE_CLOSURE_LUA).expect("compile table/closure");
    group.bench_function("table_and_closure_64_elems", |b| {
        b.iter(|| {
            work.clear();
            work.extend_from_slice(b"seed1234");
            let out = tbl_clo
                .mutate_vec_in_place(&mut work, MAX_OUT_BYTES, &mut rng, BENCH_FUEL, &[])
                .expect("table closure");
            black_box(out);
        });
    });

    let stream = compile_lua_tier_b_only(TIER_B_CHUNK_BITSTREAM_LUA).expect("compile stream codec");
    group.bench_function("bitwriter_nested_riff_crc32", |b| {
        b.iter(|| {
            work.clear();
            work.extend_from_slice(&sql_seed[..32]);
            let out = stream
                .mutate_vec_in_place(&mut work, MAX_OUT_BYTES, &mut rng, BENCH_FUEL, &[])
                .expect("stream codec");
            black_box(out);
        });
    });

    let str_cat =
        compile_lua_tier_b_only(TIER_B_STRING_CONCAT_256_LUA).expect("compile string concat 256");
    group.bench_function("string_concat_loop_256", |b| {
        b.iter(|| {
            work.clear();
            work.extend_from_slice(b"seed:");
            let out = str_cat
                .mutate_vec_in_place(&mut work, MAX_OUT_BYTES, &mut rng, BENCH_FUEL, &[])
                .expect("string concat loop");
            black_box(out);
        });
    });

    let grammar = compile_lua_tier_b_only(TIER_B_GRAMMAR_LEX_LUA).expect("compile grammar/lex");
    group.bench_function("compositional_lex_ident_grammar", |b| {
        b.iter(|| {
            work.clear();
            work.extend_from_slice(&sql_seed);
            let out = grammar
                .mutate_vec_in_place(&mut work, MAX_OUT_BYTES, &mut rng, BENCH_FUEL, &[])
                .expect("grammar + lex");
            black_box(out);
        });
    });

    group.finish();
}

criterion_group!(
    lua_benches,
    bench_compilation,
    bench_tier_a_vs_tier_b,
    bench_language_and_codec_kernels
);
criterion_main!(lua_benches);
