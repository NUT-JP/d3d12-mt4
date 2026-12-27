#include <windows.h>
#include <wine/unixlib.h>
#include <stdint.h>
#include "../include/wire.h"

static LONG volatile g_unix_initialized = 0;

static HRESULT ntstatus_to_hresult(NTSTATUS st) {
    if (st == 0) {
        return S_OK;
    }
    /* mt4-core already returns HRESULT values (0x80xxxxxx / 0x887Axxxx). */
    if (((uint32_t)st & 0xF0000000u) == 0x80000000u) {
        return (HRESULT)st;
    }
    return HRESULT_FROM_NT(st);
}

static BOOL ensure_unix_init(void) {
    if (InterlockedCompareExchange(&g_unix_initialized, 0, 0) != 0) {
        return TRUE;
    }
    NTSTATUS st = __wine_init_unix_call();
    if (st != 0) {
        return FALSE;
    }
    Mt4UnixInitArgs init_args;
    memset(&init_args, 0, sizeof(init_args));
    init_args.abi_version = MT4_WIRE_ABI_VERSION;
    st = WINE_UNIX_CALL(MT4_UNIX_INIT, &init_args);
    if (st != 0 || init_args.out_metal4_supported == 0) {
        return FALSE;
    }
    InterlockedExchange(&g_unix_initialized, 1);
    return TRUE;
}

HRESULT WINAPI mt4_unix_call(uint32_t op, void *args) {
    if (!ensure_unix_init()) {
        return E_FAIL;
    }
    NTSTATUS st = WINE_UNIX_CALL(op, args);
    return ntstatus_to_hresult(st);
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved) {
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinst);
        (void)__wine_init_unix_call();
    }
    return TRUE;
}
