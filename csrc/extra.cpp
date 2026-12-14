// l3i additions to the Luau C API. Luau leaves these to the embedder; they are the
// only pieces of the binder's C surface that are not stock Luau, and each is a thin reach into
// VM internals the public headers do not expose.

#include "lua.h"
#include "lapi.h"
#include "lgc.h"
#include "lobject.h"
#include "lstate.h"
#include "ltable.h"

#include "Luau/Bytecode.h"
#include "Luau/BytecodeUtils.h"
#include "Luau/Common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {

// Luau's assertions (enabled by build.rs) call this before trapping; without a handler a failed
// assertion is a bare SIGILL with no message.
int reportAssertion(const char* expression, const char* file, int line, const char* function)
{
    fprintf(stderr, "l3i: Luau assertion failed: %s (%s:%d, %s)\n", expression, file, line, function);
    fflush(stderr);
    return 1;
}

struct InstallAssertionHandler
{
    InstallAssertionHandler()
    {
        Luau::assertHandler() = reportAssertion;
    }
} installAssertionHandler;

// Pushes a prototype constant, as lapi.cpp's own pushes do (its api_incr_top is private to it).
void pushConstant(lua_State* L, const TValue* value)
{
    luaC_threadbarrier(L);
    setobj2s(L, L->top, value);
    api_check(L, L->top < L->ci->top);
    L->top++;
}

} // namespace

extern "C" {

// The identity of a table's or userdata's metatable without pushing it: exact-identity checks
// for untagged userdata and read-only views.
const void* lua_getmetatablepointer(lua_State* L, int objindex)
{
    const TValue* obj = luaA_toobject(L, objindex);
    if (obj == nullptr)
        return nullptr;
    switch (ttype(obj))
    {
    case LUA_TTABLE:
        return hvalue(obj)->metatable;
    case LUA_TUSERDATA:
        return uvalue(obj)->metatable;
    default:
        return nullptr;
    }
}

// Luau's heap dump (luaC_dump) with a memory-category naming callback; `file` is a FILE*.
void lua_gcdump(lua_State* L, void* file, const char* (*categoryName)(lua_State* L, uint8_t memcat))
{
    luaC_dump(L, file, categoryName);
}

// Sets a boolean fast flag by name; returns 1 when the flag exists in this build.
int luau_setfflag(const char* name, int value)
{
    for (Luau::FValue<bool>* flag = Luau::FValue<bool>::list; flag; flag = flag->next)
    {
        if (strcmp(flag->name, name) == 0)
        {
            flag->value = value != 0;
            return 1;
        }
    }
    return 0;
}

// Reads a boolean fast flag by name; returns -1 when the flag does not exist.
int luau_getfflag(const char* name)
{
    for (Luau::FValue<bool>* flag = Luau::FValue<bool>::list; flag; flag = flag->next)
        if (strcmp(flag->name, name) == 0)
            return flag->value ? 1 : 0;
    return -1;
}

// Sets an integer fast flag by name; returns 1 when it exists.
int luau_setfint(const char* name, int value)
{
    for (Luau::FValue<int>* flag = Luau::FValue<int>::list; flag; flag = flag->next)
    {
        if (strcmp(flag->name, name) == 0)
        {
            flag->value = value;
            return 1;
        }
    }
    return 0;
}

// Reads an integer fast flag by name into `out`; returns 1 when it exists.
int luau_getfint(const char* name, int* out)
{
    for (Luau::FValue<int>* flag = Luau::FValue<int>::list; flag; flag = flag->next)
    {
        if (strcmp(flag->name, name) == 0)
        {
            *out = flag->value;
            return 1;
        }
    }
    return 0;
}

// Enumerates the boolean fast flags this build registered: calls `visit` with each name and
// current value. Flags live in object files the linker kept, so the list is the truth for this
// binary, not for the headers.
void luau_visitfflags(void* context, void (*visit)(void* context, const char* name, int value))
{
    for (Luau::FValue<bool>* flag = Luau::FValue<bool>::list; flag; flag = flag->next)
        visit(context, flag->name, flag->value ? 1 : 0);
}

} // extern "C"

extern "C" {

// One call for the binder's number readers: the slot's type tag, plus the payload when it is a
// number. Replaces a lua_type + lua_tonumberx pair, and never coerces strings (lua_tonumberx
// would). Returns LUA_TNONE for a nonexistent slot.
int l3i_read_scalar(lua_State* L, int idx, double* number)
{
    const TValue* o = luaA_toobject(L, idx);
    if (o == nullptr)
        return LUA_TNONE;
    if (ttisnumber(o))
    {
        *number = nvalue(o);
        return LUA_TNUMBER;
    }
    return ttype(o);
}

// One call for tagged userdata checks: the payload pointer and the tag, or null for anything
// that is not a full userdata.
size_t l3i_userdata_payload_offset()
{
    return offsetof(Udata, data);
}

void* l3i_touserdata_tag(lua_State* L, int idx, int* tag)
{
    const TValue* o = luaA_toobject(L, idx);
    if (o == nullptr || !ttisuserdata(o))
        return nullptr;
    Udata* u = uvalue(o);
    *tag = u->tag;
    return u->data;
}

} // extern "C"

extern "C" {

// Everything a bound function's entry needs in one call: the argument count, the thread's data
// slot (the binder's per-thread record), and upvalue 1 (the closure context userdata payload,
// or null). Replaces lua_gettop + lua_getthreaddata + lua_touserdata(lua_upvalueindex(1)).
void* l3i_native_enter(lua_State* L, int* top, void** threaddata, const TValue** base)
{
    *top = int(L->top - L->base);
    *threaddata = L->userdata;
    *base = L->base;
    // Upvalue 1 straight from the running C closure: the pseudo-index route (pseudo2addr) was
    // a twentieth of a bound call.
    Closure* cl = curr_func(L);
    const TValue* uv = &cl->c.upvals[0];
    if (!ttisuserdata(uv))
        return nullptr;
    return uvalue(uv)->data;
}

// The binder reads argument slots straight from Luau's TValue layout (src/convert/raw.rs mirrors
// it). These pin the layout of this exact Luau build; a bump that moves a byte fails here.
static_assert(sizeof(TValue) == 16, "l3i mirrors a 16-byte TValue");
static_assert(offsetof(TValue, value) == 0, "l3i mirrors the value union at offset 0");
static_assert(offsetof(TValue, extra) == 8, "l3i mirrors extra at offset 8");
static_assert(offsetof(TValue, tt) == 12, "l3i mirrors the tag at offset 12");
static_assert(LUA_VECTOR_SIZE == 3, "l3i mirrors three-component vectors");
static_assert(offsetof(Udata, tag) == 3, "l3i mirrors the userdata tag at offset 3");
// `native_code::USERDATA_PAYLOAD_OFFSET` publishes this one, and a test holds them together.
static_assert(offsetof(Udata, data) == 16, "l3i mirrors the userdata payload at offset 16");
// TString holds a `next` pointer before its hash and length, so they move with the pointer
// width: 20 and 24 on 64-bit targets, 16 and 20 on 32-bit ones (wasm32). src/convert/raw.rs
// reads them with the same rule.
static_assert(offsetof(TString, len) == (sizeof(void*) == 8 ? 20 : 16), "l3i mirrors the string length");
static_assert(offsetof(TString, data) == (sizeof(void*) == 8 ? 24 : 20), "l3i mirrors the string bytes");
static_assert(sizeof(void*) == 8 || sizeof(void*) == 4, "l3i mirrors 32- and 64-bit layouts only");
static_assert(offsetof(Buffer, len) == 4, "l3i mirrors the buffer length at offset 4");
static_assert(offsetof(Buffer, data) == 8, "l3i mirrors the buffer bytes at offset 8");

// The running call's first argument slot (`L->base`): the first argument of a C function, the
// receiver of a direct userdata callback. Valid until something grows the stack.
const TValue* l3i_call_base(lua_State* L)
{
    return L->base;
}

// The slot at `idx` for the layout self-test, or null.
const TValue* l3i_stack_slot(lua_State* L, int idx)
{
    return luaA_toobject(L, idx);
}

// The light userdata tags (build.rs defines the limit; src/raw/ffi.rs mirrors it and splits it
// into the host's 0..128 and the packed scalars' 128..160).
static_assert(LUA_LUTAG_LIMIT == 160, "l3i mirrors 160 light userdata tags");

// src/bytecode_scan.rs walks chunks with these numbers before luau_load reads them.
static_assert(LBC_VERSION_MIN == 3 && LBC_VERSION_MAX == 14 && LBC_VERSION_CLASSES == 100, "bytecode versions moved");
static_assert(LBC_TYPE_VERSION_MIN == 1 && LBC_TYPE_VERSION_MAX == 3, "bytecode type versions moved");
static_assert(LBC_CONSTANT_NIL == 0 && LBC_CONSTANT_BOOLEAN == 1 && LBC_CONSTANT_NUMBER == 2 && LBC_CONSTANT_STRING == 3 &&
                  LBC_CONSTANT_IMPORT == 4 && LBC_CONSTANT_TABLE == 5 && LBC_CONSTANT_CLOSURE == 6 && LBC_CONSTANT_VECTOR == 7 &&
                  LBC_CONSTANT_TABLE_WITH_CONSTANTS == 8 && LBC_CONSTANT_INTEGER_DEPRECATED == 9 && LBC_CONSTANT_CLASS_SHAPE == 10 &&
                  LBC_CONSTANT_VECTORD == 11 && LBC_CONSTANT__COUNT == 12,
    "bytecode constant kinds moved; update src/bytecode_scan.rs");
static_assert(LFT_CALLTARGET == 0 && LFT_CONSTRUCT == 1 && LPF_INLINABLE == (1 << 3), "bytecode feedback and flags moved");
// Every type tag src/raw/ffi.rs declares: Luau 0.747 removed LUA_TINTEGER and moved every tag after
// LUA_TNUMBER down by one, and a stale tag would make a raw read match the wrong type.
static_assert(LUA_TNONE == -1 && LUA_TNIL == 0 && LUA_TBOOLEAN == 1, "l3i mirrors the type tags");
static_assert(LUA_TLIGHTUSERDATA == 2 && LUA_TNUMBER == 3 && LUA_TVECTOR == 4, "l3i mirrors the type tags");
static_assert(LUA_TSTRING == 5 && LUA_TTABLE == 6 && LUA_TFUNCTION == 7 && LUA_TUSERDATA == 8, "l3i mirrors the type tags");
static_assert(LUA_TTHREAD == 9 && LUA_TBUFFER == 10 && LUA_TCLASS == 11 && LUA_TOBJECT == 12, "l3i mirrors the type tags");
static_assert(offsetof(Udata, len) == 4, "l3i mirrors the userdata length at offset 4");
static_assert(offsetof(Udata, metatable) == 8, "l3i mirrors the userdata metatable at offset 8");

// Pushes a packed scalar on the light userdata carrier (src/packed/carrier.rs): the 64 bits in the
// value word, `tag` in `extra`, the light userdata type tag. The bits are copied, never converted
// to a pointer: most of them are not valid pointers (kind 1 alone is non-canonical on x86-64), and
// the VM only copies the word and compares it. Only the 64-bit carrier calls this.
void l3i_push_light_bits(lua_State* L, uint64_t bits, int tag)
{
    static_assert(sizeof(L->top->value) >= sizeof(bits), "the value word holds 64 bits");
    api_check(L, unsigned(tag) < LUA_LUTAG_LIMIT);
    TValue* o = L->top;
    memcpy(&o->value, &bits, sizeof(bits));
    o->extra[0] = tag;
    o->tt = LUA_TLIGHTUSERDATA;
    // lapi.cpp's api_incr_top, which is private to that file.
    api_check(L, L->top < L->ci->top);
    L->top++;
}

// A direct field getter's result as a light userdata packed scalar (src/direct/field.rs): the
// same three fields as l3i_push_light_bits, written where Luau's own direct field setters write.
void l3i_directfield_setlightbits(void* result, uint64_t bits, int tag)
{
    TValue* o = static_cast<TValue*>(result);
    memcpy(&o->value, &bits, sizeof(bits));
    o->extra[0] = tag;
    o->tt = LUA_TLIGHTUSERDATA;
}

// One call for the generated and planned dispatchers: the argument count, the thread's data
// slot (the binder's per-thread record), and the first argument slot.
int l3i_direct_enter(lua_State* L, void** threaddata, const TValue** base)
{
    *threaddata = L->userdata;
    *base = L->base;
    return lua_gettop(L);
}

// One call for vector reads: copies the components and returns 1, or returns 0 for any other
// type without touching `out`.
int l3i_read_vector(lua_State* L, int idx, float* out)
{
    const TValue* o = luaA_toobject(L, idx);
    if (o == nullptr || !ttisvector(o))
        return 0;
    const float* v = vvalue(o);
    out[0] = v[0];
    out[1] = v[1];
    out[2] = v[2];
    return 1;
}

// Whether lua_resetthread may run on `L`: it asserts the thread is not executing and holds no
// call frames unless it ended in an error, and resetting a running thread frees the stack it
// runs on.
// Whether no Lua function is running on `L`: the host called in, and a raise here would find no
// pcall above it.
int l3i_host_level(lua_State* L)
{
    return L->ci == L->base_ci;
}

int l3i_thread_resettable(lua_State* L)
{
    return !L->isactive && (L->status != LUA_OK || L->ci == L->base_ci);
}

// Whether this build of Luau checks its internal assertions (LUAU_ASSERT and api_check).
int l3i_luau_assertions(void)
{
#ifdef LUAU_ASSERTENABLED
    return 1;
#else
    return 0;
#endif
}

// Whether marking this weak reference would mark anything: the test `embeddermarkref` makes. The
// collector repeats an embedder's mark pass until it reports no progress, and a pass that marks a
// reference already marked has made none.
int l3i_weakref_unmarked(lua_State* L, int ref)
{
    if (ref <= LUA_REFNIL)
        return 0;
    const TValue* slot = luaH_getnum(hvalue(&L->global->weakregistry), ref);
    return iscollectable(slot) && iswhite(gcvalue(slot));
}

// Pushes a table listing the imports `luau_load` resolved for the Luau closure at `idx`, in its
// prototype and every one nested in it: an array of `{value, name1[, name2[, name3]]}`, one per
// GETIMPORT. The VM reads a non-nil value in place of the path for as long as the closure's
// environment is safe, and looks a nil one up at run time, so both kinds are listed: a chunk
// loaded where the path now resolves would cache it. The prototypes are walked with a Lua table
// for a work stack, not recursion. Every prototype must be built: a closure `luau_load` made, not
// `luau_loadlazy`. Raises only on out of memory.
void l3i_push_resolved_imports(lua_State* L, int idx)
{
    const TValue* o = luaA_toobject(L, idx);
    api_check(L, ttisfunction(o) && !clvalue(o)->isC);
    Proto* root = clvalue(o)->l.p;
    lua_createtable(L, 0, 0);
    int list = lua_gettop(L);
    lua_createtable(L, 4, 0);
    int work = lua_gettop(L);
    int pending = 0;
    int listed = 0;
    lua_pushlightuserdata(L, root);
    lua_rawseti(L, work, ++pending);
    while (pending > 0)
    {
        lua_rawgeti(L, work, pending);
        Proto* p = static_cast<Proto*>(lua_touserdata(L, -1));
        lua_pop(L, 1);
        lua_pushnil(L);
        lua_rawseti(L, work, pending--);
        for (int child = 0; child < p->sizep; ++child)
        {
            lua_pushlightuserdata(L, p->p[child]);
            lua_rawseti(L, work, ++pending);
        }
        for (int pc = 0; pc < p->sizecode;)
        {
            Instruction insn = p->code[pc];
            LuauOpcode op = LuauOpcode(LUAU_INSN_OP(insn));
            if (op == LOP_GETIMPORT && pc + 1 < p->sizecode)
            {
                const TValue* kv = &p->k[LUAU_INSN_D(insn)];
                uint32_t aux = p->code[pc + 1];
                int count = int(aux >> 30);
                if (count >= 1 && count <= 3)
                {
                    lua_createtable(L, count + 1, 0);
                    pushConstant(L, kv);
                    lua_rawseti(L, -2, 1);
                    int ids[3] = {int(aux >> 20) & 1023, int(aux >> 10) & 1023, int(aux) & 1023};
                    for (int part = 0; part < count; ++part)
                    {
                        pushConstant(L, &p->k[ids[part]]);
                        lua_rawseti(L, -2, part + 2);
                    }
                    lua_rawseti(L, list, ++listed);
                }
            }
            pc += Luau::getOpLength(op);
        }
    }
    lua_pop(L, 1);
}

// What the seal recorded for the value at `idx`, in the weak set the registry holds under the light
// userdata `key` (src/seal.rs): 0 nothing (or not a table), 1 prepared, 2 committed. Reads raw,
// uses no stack and allocates nothing, so it is safe anywhere, protected or not.
int l3i_seal_state(lua_State* L, int idx, void* key)
{
    const TValue* o = luaA_toobject(L, idx);
    if (!ttistable(o))
        return 0;
    TValue k;
    setpvalue(&k, key, 0);
    const TValue* set = luaH_get(hvalue(registry(L)), &k);
    if (!ttistable(set))
        return 0;
    const TValue* recorded = luaH_get(hvalue(set), o);
    if (ttisnil(recorded))
        return 0;
    return ttisboolean(recorded) && bvalue(recorded) ? 2 : 1;
}

} // extern "C"

// Export inlining (src/exports.rs): what identifies a compiled function, and the prototypes of a
// chunk compiled to be summarized.
namespace
{
struct Fnv
{
    uint64_t hash = 14695981039346656037ull;
    void bytes(const void* data, size_t size)
    {
        const unsigned char* at = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < size; ++i)
        {
            hash ^= at[i];
            hash *= 1099511628211ull;
        }
    }
    void word(uint64_t value)
    {
        unsigned char little[8];
        for (int i = 0; i < 8; ++i)
            little[i] = (unsigned char)(value >> (8 * i));
        bytes(little, sizeof(little));
    }
};

// A function's code, its constants' values and its shape. An import is hashed as a kind: the
// value a load resolved it to depends on the environment, and its path is in the code. False
// where a constant is of a kind this does not identify by value.
bool fingerprint(const Proto* p, uint64_t* out)
{
    Fnv f;
    f.word(p->numparams);
    f.word(p->nups);
    f.word(p->is_vararg);
    f.word(p->maxstacksize);
    f.word(p->sizecode);
    f.word(p->sizek);
    f.word(p->sizep);
    bool* imports = p->sizek ? static_cast<bool*>(calloc(size_t(p->sizek), sizeof(bool))) : nullptr;
    if (p->sizek && !imports)
        return false;
    for (int pc = 0; pc < p->sizecode;)
    {
        const Instruction insn = p->code[pc];
        const LuauOpcode op = LuauOpcode(LUAU_INSN_OP(insn));
        if (op == LOP_GETIMPORT && LUAU_INSN_D(insn) >= 0 && LUAU_INSN_D(insn) < p->sizek)
            imports[LUAU_INSN_D(insn)] = true;
        pc += Luau::getOpLength(op);
    }
    // The interpreter patches instructions as it runs them (`VM_PATCH_*` in lvmexecute.cpp): the
    // cache slot in a table or global access's C, a userdata access's opcode and the slot in its
    // AUX, a call's feedback slot, a coverage counter. Those parts are left out, and a userdata
    // access counts as the table access it falls back to, so a function hashes the same however
    // much it ran.
    for (int pc = 0; pc < p->sizecode;)
    {
        Instruction insn = p->code[pc];
        LuauOpcode op = LuauOpcode(LUAU_INSN_OP(insn));
        const int length = Luau::getOpLength(op);
        uint32_t aux = length > 1 && pc + 1 < p->sizecode ? p->code[pc + 1] : 0;
        switch (op)
        {
        case LOP_GETUDATAKS:
            op = LOP_GETTABLEKS;
            break;
        case LOP_SETUDATAKS:
            op = LOP_SETTABLEKS;
            break;
        case LOP_NAMECALLUDATA:
            op = LOP_NAMECALL;
            break;
        default:
            break;
        }
        switch (op)
        {
        case LOP_GETGLOBAL:
        case LOP_SETGLOBAL:
            insn &= 0x00ffffffu;
            break;
        case LOP_GETTABLEKS:
        case LOP_SETTABLEKS:
        case LOP_NAMECALL:
            insn &= 0x00ffffffu;
            aux &= 0xffffu;
            break;
        case LOP_CALLFB:
            aux = 0;
            break;
        case LOP_COVERAGE:
            insn &= 0xffu;
            break;
        default:
            break;
        }
        insn = (insn & ~0xffu) | uint8_t(op);
        f.word(insn);
        if (length > 1)
            f.word(aux);
        pc += length;
    }
    bool known = true;
    for (int i = 0; i < p->sizek && known; ++i)
    {
        const TValue* k = &p->k[i];
        if (imports[i])
        {
            f.word(4);
            continue;
        }
        switch (ttype(k))
        {
        case LUA_TNIL:
            f.word(0);
            break;
        case LUA_TBOOLEAN:
            f.word(1);
            f.word(bvalue(k) ? 1 : 0);
            break;
        case LUA_TNUMBER:
        {
            const double number = nvalue(k);
            uint64_t bits;
            memcpy(&bits, &number, sizeof(bits));
            f.word(2);
            f.word(bits);
            break;
        }
        case LUA_TSTRING:
            f.word(3);
            f.word(tsvalue(k)->len);
            f.bytes(getstr(tsvalue(k)), tsvalue(k)->len);
            break;
        case LUA_TVECTOR:
        {
            const float* v = vvalue(k);
            f.word(7);
            f.bytes(v, 3 * sizeof(float));
            break;
        }
        default:
            known = false;
        }
    }
    free(imports);
    *out = f.hash;
    return known;
}

void* exportsAlloc(void*, void* ptr, size_t, size_t size)
{
    if (size == 0)
    {
        free(ptr);
        return nullptr;
    }
    return realloc(ptr, size);
}

// A growable malloc'd buffer that stops growing once an allocation fails.
struct Out
{
    char* data = nullptr;
    size_t size = 0, capacity = 0;
    bool failed = false;
    void put(const char* text, size_t length)
    {
        if (failed)
            return;
        if (size + length > capacity)
        {
            size_t grown = capacity ? capacity * 2 : 256;
            while (grown < size + length)
                grown *= 2;
            char* moved = static_cast<char*>(realloc(data, grown));
            if (!moved)
            {
                failed = true;
                return;
            }
            data = moved;
            capacity = grown;
        }
        memcpy(data + size, text, length);
        size += length;
    }
    void hex(const char* text, size_t length)
    {
        static const char digits[] = "0123456789abcdef";
        if (length == 0)
            put("-", 1);
        for (size_t i = 0; i < length; ++i)
        {
            const char pair[2] = {digits[(unsigned char)text[i] >> 4], digits[(unsigned char)text[i] & 15]};
            put(pair, 2);
        }
    }
};
} // namespace

extern "C" {
// 1 and `*out`, the function's fingerprint, where the value at `idx` is a Luau function whose
// constants the fingerprint identifies; 0 otherwise. Reads only: safe anywhere.
int l3i_function_fingerprint(lua_State* L, int idx, uint64_t* out)
{
    const TValue* o = luaA_toobject(L, idx);
    if (!ttisfunction(o) || clvalue(o)->isC)
        return 0;
    return fingerprint(clvalue(o)->l.p, out) ? 1 : 0;
}

// Every prototype of `bytecode`, loaded into a state of its own, one line each:
// `<debugname> <linedefined> <fingerprint or -> <nups> <numparams> <is_vararg>` and then each
// upvalue's name, names in hex. Malloc'd, `*outsize` bytes; a leading NUL and the message where
// the chunk does not load; null when memory runs out.
char* l3i_export_protos(const char* bytecode, size_t size, size_t* outsize)
{
    *outsize = 0;
    lua_State* L = lua_newstate(exportsAlloc, nullptr);
    if (!L)
        return nullptr;
    Out out;
    if (luau_load(L, "=summary", bytecode, size, 0) != 0)
    {
        size_t length = 0;
        const char* message = lua_tolstring(L, -1, &length);
        out.put("", 1);
        out.put(message, length);
    }
    else
    {
        // A chunk's prototypes form a tree; walk it with a work list.
        Out work;
        Proto* root = clvalue(luaA_toobject(L, -1))->l.p;
        work.put(reinterpret_cast<const char*>(&root), sizeof(root));
        while (work.size > 0 && !work.failed && !out.failed)
        {
            Proto* p;
            work.size -= sizeof(p);
            memcpy(&p, work.data + work.size, sizeof(p));
            for (int child = 0; child < p->sizep; ++child)
                work.put(reinterpret_cast<const char*>(&p->p[child]), sizeof(Proto*));
            const char* name = p->debugname ? getstr(p->debugname) : "";
            out.hex(name, strlen(name));
            char line[96];
            uint64_t hash = 0;
            const int length = fingerprint(p, &hash)
                                   ? snprintf(line, sizeof(line), " %d %016llx %d %d %d", p->linedefined, (unsigned long long)hash,
                                         int(p->nups), int(p->numparams), int(p->is_vararg))
                                   : snprintf(line, sizeof(line), " %d - %d %d %d", p->linedefined, int(p->nups), int(p->numparams),
                                         int(p->is_vararg));
            out.put(line, size_t(length));
            for (int i = 0; i < p->sizeupvalues; ++i)
            {
                const char* upvalue = p->upvalues[i] ? getstr(p->upvalues[i]) : "";
                out.put(" ", 1);
                out.hex(upvalue, strlen(upvalue));
            }
            out.put("\n", 1);
        }
        out.failed |= work.failed;
        free(work.data);
    }
    lua_close(L);
    if (out.failed)
    {
        free(out.data);
        return nullptr;
    }
    *outsize = out.size;
    return out.data ? out.data : static_cast<char*>(malloc(1));
}
} // extern "C"
