/* Linux only. Fault-inject thread creation at link time, outside the library. */
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>

int ns_init(int);
int ns_get_threads(void);
void ns_shutdown(void);
void ns_pack_b_fp32(const float *, float *, int, int);
void ns_gemm_relu_fp32(const float *, const float *, float *, int, int, int);

static int fail_at;
static int attempts;
int __real_pthread_create(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);

int __wrap_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                          void *(*start)(void *), void *arg) {
    if (++attempts == fail_at) return EAGAIN;
    return __real_pthread_create(thread, attr, start, arg);
}

static void check_work(void) {
    /* Two full column panels force worker participation in the normal case. */
    float a[8], b[64], packed[64], c[8 * 64] = {0};
    for (int i = 0; i < 8; ++i) a[i] = i + 1;
    for (int j = 0; j < 64; ++j) b[j] = j - 1;
    ns_pack_b_fp32(b, packed, 1, 64);
    ns_gemm_relu_fp32(a, packed, c, 8, 64, 1);
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 64; ++j)
            assert(c[i * 64 + j] == (b[j] < 0 ? 0 : a[i] * b[j]));
}

int main(void) {
    for (int n = 1; n <= 3; ++n) {
        attempts = 0;
        fail_at = n;
        int count = ns_init(4);
        check_work();
        assert(count == 1 && ns_get_threads() == 1);
        assert(attempts == n);
        fail_at = 0;
        assert(ns_init(3) == 3);
        check_work();
        ns_shutdown();
        ns_shutdown();
    }
    puts("NeuralSplice worker fallback, retry and shutdown passed");
    return 0;
}
