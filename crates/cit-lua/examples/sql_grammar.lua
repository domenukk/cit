-- Example quote-safe SQL identifier extraction, lexing, and weighted grammar rewrite for `cit-lua`.
local KIND_INT = "int"

local SQL_RULES = {
    expr = {
        { w = 2, { "nt", "atom" } },
        {
            w = 3,
            "(",
            { "nt", "atom" },
            " ",
            { "oneof", "+", "-", "*", "%" },
            " ",
            { "nt", "expr" },
            ")",
        },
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
    local ints = {}
    for i = 1, #toks do
        if toks[i].kind == KIND_INT then ints[#ints + 1] = toks[i] end
    end
    local target = cit.pick(ints)
    if not target then return buf end
    local syn = cit.grammar_expand(SQL_RULES, "expr", 4, { cols = ids })
    return cit.splice(buf, target.pos, target.end_pos - target.pos + 1, syn)
end
