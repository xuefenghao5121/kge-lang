#include <stdint.h>
#include <stddef.h>
#include <dlfcn.h>
#include <stdio.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
typedef int aclError;
typedef int (*aclrtMemcpy_t)(void *, size_t, const void *, size_t, int);
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;
static int g_expected_aiv = 0;
static int g_done_aiv = 0;
static int g_kernel_tasks = 0;

extern "C" void aiv_done_wrap(void* self, unsigned int id) asm("_ZN9stars_top8aiv_doneEj");
extern "C" void aiv_done_wrap(void* self, unsigned int id) {
    static void (*real)(void*, unsigned int) = 0;
    if (!real) real = (void (*)(void*, unsigned int))dlsym(RTLD_NEXT, "_ZN9stars_top8aiv_doneEj");
    if (real) real(self, id);
    pthread_mutex_lock(&g_mu);
    g_done_aiv++;
    fprintf(stderr, "[SIMWAIT] aiv_done id=%u done=%d expected=%d\n", id, g_done_aiv, g_expected_aiv);
    pthread_cond_broadcast(&g_cv);
    pthread_mutex_unlock(&g_mu);
}
extern "C" int sqe_wrap(void* self, void* sp_ptr, unsigned long a2, unsigned int a3) asm("_ZN9stars_top11sqe_extractESt10shared_ptrI14stars_sqe_infoEmj");
extern "C" int sqe_wrap(void* self, void* sp_ptr, unsigned long a2, unsigned int a3) {
    static int (*real)(void*, void*, unsigned long, unsigned int) = 0;
    if (!real) real = (int (*)(void*, void*, unsigned long, unsigned int))dlsym(RTLD_NEXT, "_ZN9stars_top11sqe_extractESt10shared_ptrI14stars_sqe_infoEmj");
    int ok = real ? real(self, sp_ptr, a2, a3) : 0;
    if (ok) {
        void* obj = sp_ptr ? *(void**)sp_ptr : 0;
        unsigned ty = obj ? (*(unsigned char*)((char*)obj + 8) & 0x3f) : 0xffff;
        unsigned bd = obj ? *(uint16_t*)((char*)obj + 10) : 0;
        if (ty == 0) {
            if (bd == 0) bd = 1;
            pthread_mutex_lock(&g_mu);
            g_kernel_tasks++;
            g_expected_aiv += (int)bd;
            fprintf(stderr, "[SIMWAIT] kernel sqe: sq=%u type=%u blockdim=%u expected=%d tasks=%d\n", a3, ty, bd, g_expected_aiv, g_kernel_tasks);
            pthread_cond_broadcast(&g_cv);
            pthread_mutex_unlock(&g_mu);
        }
    }
    return ok;
}
static void wait_done(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 10;
    pthread_mutex_lock(&g_mu);
    while (g_expected_aiv == 0 || g_done_aiv < g_expected_aiv) {
        int rc = pthread_cond_timedwait(&g_cv, &g_mu, &ts);
        if (rc != 0) {
            fprintf(stderr, "[SIMWAIT] timeout done=%d expected=%d\n", g_done_aiv, g_expected_aiv);
            break;
        }
    }
    fprintf(stderr, "[SIMWAIT] wait_done done=%d expected=%d\n", g_done_aiv, g_expected_aiv);
    pthread_mutex_unlock(&g_mu);
}
extern "C" aclError aclrtGetStreamAvailableNum(uint32_t *streamCount) { if (streamCount) *streamCount = 64; return 0; }
extern "C" aclError aclrtGetStreamAvailableNumImpl(uint32_t *streamCount) { if (streamCount) *streamCount = 64; return 0; }
extern "C" aclError aclrtMemcpy(void *dst, size_t destMax, const void *src, size_t count, int kind) {
    static aclrtMemcpy_t real = 0;
    if (!real) real = (aclrtMemcpy_t)dlsym(RTLD_NEXT, "aclrtMemcpy");
    int mapped = kind;
    if (kind == 5) mapped = 1;
    if (mapped == 2) wait_done();
    int r = real(dst, destMax, src, count, mapped);
    fprintf(stderr, "[SIMFIX] aclrtMemcpy dst=%p max=%zu src=%p n=%zu kind=%d->%d ret=%d(0x%x)\n",
            dst, destMax, src, count, kind, mapped, r, r);
    return r;
}
