/*
 * Native Windows C 4-Silicon Telemetry Daemon (NVML + Win32 PDH + WinSock2)
 *
 * Replaces Python CIM/PowerShell polling + nvidia-smi.exe subprocess spawns
 * with zero-spawn in-process nvml.dll + PDH counters serving JSON on
 * http://127.0.0.1:<port>/hw (default 52626).
 *
 * Degrades cleanly to AMD-only mode if nvml.dll is absent.
 * Build: see build.ps1 (clang -O2 -std=c11 quad_hw_probe.c -lpdh -lws2_32).
 */

#ifndef _WIN32
#error "quad_hw_probe.c targets Windows (Win32 PDH + WinSock2 + optional NVML)."
#endif

#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#pragma comment(lib, "pdh.lib")
#pragma comment(lib, "ws2_32.lib")

/* Minimal NVML ABI subset loaded dynamically via GetProcAddress. */
typedef void* nvmlDevice_t;
typedef int nvmlReturn_t;
typedef struct {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;
typedef struct {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

typedef nvmlReturn_t (*fn_nvmlInit_v2)(void);
typedef nvmlReturn_t (*fn_nvmlShutdown)(void);
typedef nvmlReturn_t (*fn_nvmlDeviceGetHandleByIndex_v2)(unsigned int, nvmlDevice_t*);
typedef nvmlReturn_t (*fn_nvmlDeviceGetUtilizationRates)(nvmlDevice_t, nvmlUtilization_t*);
typedef nvmlReturn_t (*fn_nvmlDeviceGetMemoryInfo)(nvmlDevice_t, nvmlMemory_t*);

static HMODULE g_nvml_lib = NULL;
static nvmlDevice_t g_nvml_dev = NULL;
static fn_nvmlShutdown g_nvml_shutdown = NULL;
static fn_nvmlDeviceGetUtilizationRates g_nvml_util = NULL;
static fn_nvmlDeviceGetMemoryInfo g_nvml_mem = NULL;
static int g_nvml_ok = 0;

static void init_nvml(void) {
    g_nvml_lib = LoadLibraryA("nvml.dll");
    if (!g_nvml_lib) return;
    fn_nvmlInit_v2 p_init = (fn_nvmlInit_v2)GetProcAddress(g_nvml_lib, "nvmlInit_v2");
    fn_nvmlDeviceGetHandleByIndex_v2 p_get = (fn_nvmlDeviceGetHandleByIndex_v2)GetProcAddress(g_nvml_lib, "nvmlDeviceGetHandleByIndex_v2");
    g_nvml_shutdown = (fn_nvmlShutdown)GetProcAddress(g_nvml_lib, "nvmlShutdown");
    g_nvml_util = (fn_nvmlDeviceGetUtilizationRates)GetProcAddress(g_nvml_lib, "nvmlDeviceGetUtilizationRates");
    g_nvml_mem = (fn_nvmlDeviceGetMemoryInfo)GetProcAddress(g_nvml_lib, "nvmlDeviceGetMemoryInfo");
    if (!p_init || !p_get || !g_nvml_util || !g_nvml_mem) return;
    if (p_init() != 0) return;
    if (p_get(0, &g_nvml_dev) != 0) {
        if (g_nvml_shutdown) g_nvml_shutdown();
        return;
    }
    g_nvml_ok = 1;
}

static SRWLOCK g_json_lock = SRWLOCK_INIT;
static char g_json_buf[2048] = "{\"ok\":false,\"engine\":\"c-nvml-pdh\"}";
static size_t g_json_len = 34;
static volatile LONG g_running = 1;
static int g_interval_ms = 1000;

static double unix_now(void) {
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    ULARGE_INTEGER ui;
    ui.LowPart = ft.dwLowDateTime;
    ui.HighPart = ft.dwHighDateTime;
    /* Windows epoch (1601) -> Unix epoch (1970) in 100ns ticks. */
    return (double)(ui.QuadPart - 116444736000000000ULL) / 10000000.0;
}

static double perf_ms_since(LARGE_INTEGER t0, LARGE_INTEGER freq) {
    LARGE_INTEGER t1;
    QueryPerformanceCounter(&t1);
    return (double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)freq.QuadPart;
}

/* Extract lowercase LUID ("luid_0xXXXXXXXX_0xXXXXXXXX") and engtype from PDH instance name. */
static int parse_luid_and_eng(const wchar_t* name, char* luid_out, size_t luid_sz, char* eng_out, size_t eng_sz) {
    const wchar_t* lp = wcsstr(name, L"luid_0x");
    if (!lp) {
        /* Try case-insensitive fallback */
        wchar_t lower[512];
        size_t i = 0;
        for (; name[i] && i < 511; ++i) lower[i] = (wchar_t)towlower(name[i]);
        lower[i] = 0;
        lp = wcsstr(lower, L"luid_0x");
        if (!lp) return 0;
        size_t off = (size_t)(lp - lower);
        lp = name + off;
    }
    size_t li = 0;
    const wchar_t* p = lp;
    int underscores = 0;
    while (*p && li + 1 < luid_sz) {
        wchar_t ch = *p;
        if (ch == L'_') {
            underscores++;
            if (underscores >= 3) break;
        }
        if (!(iswalnum(ch) || ch == L'_')) break;
        luid_out[li++] = (char)tolower((int)(ch & 0x7F));
        ++p;
    }
    luid_out[li] = '\0';

    eng_out[0] = '\0';
    const wchar_t* ep = wcsstr(p, L"engtype_");
    if (!ep) {
        wchar_t lower[512];
        size_t i = 0;
        for (; p[i] && i < 511; ++i) lower[i] = (wchar_t)towlower(p[i]);
        lower[i] = 0;
        const wchar_t* le = wcsstr(lower, L"engtype_");
        if (le) ep = p + (le - lower);
    }
    if (ep) {
        ep += 8; /* skip "engtype_" */
        size_t ei = 0;
        while (*ep && ei + 1 < eng_sz) {
            wchar_t ch = *ep;
            if (!(iswalnum(ch) || ch == L'_')) break;
            eng_out[ei++] = (char)tolower((int)(ch & 0x7F));
            ++ep;
        }
        eng_out[ei] = '\0';
    }
    return li > 7 && eng_out[0] != '\0';
}

#define MAX_LUIDS 32
#define ENG_OFA_VR   (1u << 0)
#define ENG_3D       (1u << 1)
#define ENG_COMPUTE  (1u << 2)
#define ENG_VIDEO    (1u << 3)
#define ENG_OTHER    (1u << 4)

typedef struct {
    char luid[48];
    unsigned int mask;
    double max_util;
    double sum_util;
} LuidInfo;

static int find_or_add_luid(LuidInfo* arr, int* count, const char* luid) {
    for (int i = 0; i < *count; ++i) {
        if (strcmp(arr[i].luid, luid) == 0) return i;
    }
    if (*count >= MAX_LUIDS) return -1;
    int idx = (*count)++;
    strncpy(arr[idx].luid, luid, sizeof(arr[idx].luid) - 1);
    arr[idx].luid[sizeof(arr[idx].luid) - 1] = '\0';
    arr[idx].mask = 0;
    arr[idx].max_util = 0.0;
    arr[idx].sum_util = 0.0;
    return idx;
}

static DWORD WINAPI sampler_thread(LPVOID _arg) {
    (void)_arg;
    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);

    PDH_HQUERY query = NULL;
    PDH_HCOUNTER cpu_ctr = NULL;
    PDH_HCOUNTER gpu_ctr = NULL;
    int pdh_ok = 0;

    if (PdhOpenQueryW(NULL, 0, &query) == ERROR_SUCCESS) {
        PDH_STATUS s1 = PdhAddEnglishCounterW(query, L"\\Processor(_Total)\\% Processor Time", 0, &cpu_ctr);
        PDH_STATUS s2 = PdhAddEnglishCounterW(query, L"\\GPU Engine(*)\\Utilization Percentage", 0, &gpu_ctr);
        if (s1 == ERROR_SUCCESS && s2 == ERROR_SUCCESS) {
            PdhCollectQueryData(query);
            pdh_ok = 1;
        }
    }

    DWORD buf_bytes = 256 * 1024;
    PDH_FMT_COUNTERVALUE_ITEM_W* items = (PDH_FMT_COUNTERVALUE_ITEM_W*)malloc(buf_bytes);
    if (!items) return 1;

    char rtx_luid[48] = "";
    char igpu_luid[48] = "";
    char npu_luid[48] = "";

    /* Allow initial rate counter interval to populate. */
    Sleep(250);

    while (InterlockedCompareExchange(&g_running, 1, 1)) {
        LARGE_INTEGER t0;
        QueryPerformanceCounter(&t0);

        double cpu_pct = 0.0;
        double igpu_pct = 0.0;
        double npu_pct = 0.0;
        double rtx_pdh_pct = 0.0;
        double rtx_pct = 0.0;
        unsigned long long vram_used_mib = 0;
        unsigned long long vram_total_mib = 0;

        if (g_nvml_ok) {
            nvmlUtilization_t u;
            nvmlMemory_t m;
            if (g_nvml_util(g_nvml_dev, &u) == 0) {
                rtx_pct = (double)u.gpu;
            }
            if (g_nvml_mem(g_nvml_dev, &m) == 0) {
                vram_used_mib = m.used / (1024ULL * 1024ULL);
                vram_total_mib = m.total / (1024ULL * 1024ULL);
            }
        }

        if (pdh_ok && PdhCollectQueryData(query) == ERROR_SUCCESS) {
            PDH_FMT_COUNTERVALUE cval;
            if (PdhGetFormattedCounterValue(cpu_ctr, PDH_FMT_DOUBLE, NULL, &cval) == ERROR_SUCCESS) {
                cpu_pct = cval.doubleValue;
                if (cpu_pct < 0.0) cpu_pct = 0.0;
                if (cpu_pct > 100.0) cpu_pct = 100.0;
            }

            DWORD need = buf_bytes;
            DWORD n_items = 0;
            PDH_STATUS st = PdhGetFormattedCounterArrayW(gpu_ctr, PDH_FMT_DOUBLE, &need, &n_items, items);
            if (st == PDH_MORE_DATA && need > buf_bytes) {
                buf_bytes = need + 32768;
                PDH_FMT_COUNTERVALUE_ITEM_W* tmp = (PDH_FMT_COUNTERVALUE_ITEM_W*)realloc(items, buf_bytes);
                if (tmp) {
                    items = tmp;
                    need = buf_bytes;
                    n_items = 0;
                    st = PdhGetFormattedCounterArrayW(gpu_ctr, PDH_FMT_DOUBLE, &need, &n_items, items);
                }
            }
            if (st == ERROR_SUCCESS && n_items > 0) {
                LuidInfo luids[MAX_LUIDS];
                int nl = 0;
                char luid[48], eng[48];
                for (DWORD i = 0; i < n_items; ++i) {
                    if (!items[i].szName) continue;
                    if (!parse_luid_and_eng(items[i].szName, luid, sizeof(luid), eng, sizeof(eng))) continue;
                    int idx = find_or_add_luid(luids, &nl, luid);
                    if (idx < 0) continue;

                    if (strcmp(eng, "ofa_0") == 0 || strcmp(eng, "vr") == 0) {
                        luids[idx].mask |= ENG_OFA_VR;
                    } else if (strcmp(eng, "3d") == 0) {
                        luids[idx].mask |= ENG_3D;
                    } else if (strcmp(eng, "compute") == 0) {
                        luids[idx].mask |= ENG_COMPUTE;
                    } else if (strcmp(eng, "video") == 0 || strncmp(eng, "videodecode", 11) == 0 || strncmp(eng, "videoencode", 11) == 0 || strncmp(eng, "videocodec", 10) == 0) {
                        luids[idx].mask |= ENG_VIDEO;
                    } else {
                        luids[idx].mask |= ENG_OTHER;
                    }

                    double u = items[i].FmtValue.doubleValue;
                    if (u > 0.0 && items[i].FmtValue.CStatus <= PDH_CSTATUS_NEW_DATA) {
                        luids[idx].sum_util += u;
                        if (u > luids[idx].max_util) luids[idx].max_util = u;
                    }
                }

                /* Classify LUIDs from engine signature bitmask. */
                for (int i = 0; i < nl; ++i) {
                    unsigned int m = luids[i].mask;
                    if (m & ENG_OFA_VR) {
                        strncpy(rtx_luid, luids[i].luid, sizeof(rtx_luid) - 1);
                        rtx_pdh_pct = luids[i].max_util;
                    } else if ((m & (ENG_3D | ENG_COMPUTE | ENG_VIDEO)) == (ENG_3D | ENG_COMPUTE | ENG_VIDEO)) {
                        strncpy(igpu_luid, luids[i].luid, sizeof(igpu_luid) - 1);
                        igpu_pct = luids[i].max_util;
                    } else if (m == ENG_COMPUTE) {
                        strncpy(npu_luid, luids[i].luid, sizeof(npu_luid) - 1);
                        npu_pct = luids[i].sum_util;
                    }
                }
            }
        }

        if (!g_nvml_ok && rtx_luid[0]) rtx_pct = rtx_pdh_pct;
        if (igpu_pct > 100.0) igpu_pct = 100.0;
        if (npu_pct > 100.0) npu_pct = 100.0;
        if (rtx_pct > 100.0) rtx_pct = 100.0;

        double poll_ms = perf_ms_since(t0, freq);
        double ts = unix_now();

        char tmp_json[2048];
        int n = snprintf(
            tmp_json,
            sizeof(tmp_json),
            "{\"ok\":true,\"ts\":%.6f,\"rtx_util_pct\":%.1f,\"rtx_vram_used_mib\":%llu,"
            "\"rtx_vram_total_mib\":%llu,\"igpu_util_pct\":%.1f,\"npu_util_pct\":%.1f,"
            "\"cpu_util_pct\":%.1f,\"luid_map\":{\"rtx\":\"%s\",\"igpu\":\"%s\",\"npu\":\"%s\"},"
            "\"engine\":\"c-nvml-pdh\",\"poll_ms\":%.3f}",
            ts, rtx_pct, vram_used_mib, vram_total_mib, igpu_pct, npu_pct, cpu_pct,
            rtx_luid, igpu_luid, npu_luid, poll_ms
        );
        if (n > 0 && n < (int)sizeof(tmp_json)) {
            AcquireSRWLockExclusive(&g_json_lock);
            memcpy(g_json_buf, tmp_json, (size_t)n + 1);
            g_json_len = (size_t)n;
            ReleaseSRWLockExclusive(&g_json_lock);
        }

        Sleep((DWORD)g_interval_ms);
    }

    free(items);
    if (query) PdhCloseQuery(query);
    return 0;
}

static void handle_client(SOCKET cs) {
    char req[2048];
    int n = recv(cs, req, sizeof(req) - 1, 0);
    if (n <= 0) {
        closesocket(cs);
        return;
    }
    req[n] = '\0';

    /* Only serve GET /hw or GET /health. */
    int ok_path = (strncmp(req, "GET /hw", 7) == 0 && (req[7] == ' ' || req[7] == '?')) ||
                  (strncmp(req, "GET /health", 11) == 0 && (req[11] == ' ' || req[11] == '?'));
    if (!ok_path) {
        const char* r404 = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        send(cs, r404, (int)strlen(r404), 0);
        closesocket(cs);
        return;
    }

    char body[2048];
    size_t blen;
    AcquireSRWLockShared(&g_json_lock);
    blen = g_json_len;
    memcpy(body, g_json_buf, blen);
    ReleaseSRWLockShared(&g_json_lock);

    char hdr[256];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
        blen
    );
    send(cs, hdr, hlen, 0);
    send(cs, body, (int)blen, 0);
    closesocket(cs);
}

int main(int argc, char** argv) {
    int port = 52626;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--interval-ms") == 0 && i + 1 < argc) {
            g_interval_ms = atoi(argv[++i]);
            if (g_interval_ms < 100) g_interval_ms = 100;
        }
    }

    init_nvml();
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "WSAStartup failed\n");
        return 1;
    }

    HANDLE th = CreateThread(NULL, 0, sampler_thread, NULL, 0, NULL);

    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) {
        fprintf(stderr, "socket() failed\n");
        return 1;
    }
    int opt = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((u_short)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (bind(ls, (struct sockaddr*)&addr, sizeof(addr)) != 0 || listen(ls, 64) != 0) {
        fprintf(stderr, "bind/listen on 127.0.0.1:%d failed\n", port);
        closesocket(ls);
        WSACleanup();
        return 1;
    }

    printf("quad_hw_probe (c-nvml-pdh, nvml=%s) listening on http://127.0.0.1:%d/hw\n",
           g_nvml_ok ? "yes" : "no", port);
    fflush(stdout);

    for (;;) {
        SOCKET cs = accept(ls, NULL, NULL);
        if (cs == INVALID_SOCKET) continue;
        handle_client(cs);
    }

    InterlockedExchange(&g_running, 0);
    if (th) { WaitForSingleObject(th, 3000); CloseHandle(th); }
    closesocket(ls);
    WSACleanup();
    if (g_nvml_ok && g_nvml_shutdown) g_nvml_shutdown();
    if (g_nvml_lib) FreeLibrary(g_nvml_lib);
    return 0;
}
