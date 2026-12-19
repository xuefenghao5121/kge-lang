#include <stdint.h>
#include <stddef.h>
#include <dlfcn.h>
#include <stdio.h>
typedef int aclError;
typedef int (*aclrtMemcpy_t)(void *, size_t, const void *, size_t, int);
extern "C" aclError aclrtGetStreamAvailableNum(uint32_t *streamCount) { if (streamCount) *streamCount = 64; return 0; }
extern "C" aclError aclrtGetStreamAvailableNumImpl(uint32_t *streamCount) { if (streamCount) *streamCount = 64; return 0; }
extern "C" aclError aclrtSynchronizeStream(void *stream) { (void)stream; return 0; }
extern "C" aclError aclrtSynchronizeStreamWithTimeout(void *stream, int timeout) { (void)stream; (void)timeout; return 0; }
extern "C" aclError aclrtMemcpy(void *dst, size_t destMax, const void *src, size_t count, int kind) {
    static aclrtMemcpy_t real = 0;
    if (!real) real = (aclrtMemcpy_t)dlsym(RTLD_NEXT, "aclrtMemcpy");
    int mapped = kind;
    if (kind == 5) mapped = 1;
    int r = real ? real(dst, destMax, src, count, mapped) : -1;
    return r;
}
