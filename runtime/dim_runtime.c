// dim_runtime.c — Dim Language Runtime Library
//
// This file provides the runtime support for Dim-compiled programs.
// It implements memory allocation, I/O operations, and other primitives.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// Memory Allocation
// ============================================================================

void* dim_alloc(size_t size) {
    void* ptr = malloc(size);
    if (!ptr) {
        fprintf(stderr, "Dim: memory allocation failed\n");
        exit(1);
    }
    return ptr;
}

void* dim_alloc_array(size_t count, size_t elem_size) {
    void* ptr = calloc(count, elem_size);
    if (!ptr && count > 0) {
        fprintf(stderr, "Dim: memory allocation failed\n");
        exit(1);
    }
    return ptr;
}

void dim_dealloc(void* ptr) {
    free(ptr);
}

void* dim_realloc(void* ptr, size_t new_size) {
    void* new_ptr = realloc(ptr, new_size);
    if (!new_ptr && new_size > 0) {
        fprintf(stderr, "Dim: memory reallocation failed\n");
        exit(1);
    }
    return new_ptr;
}

// ============================================================================
// I/O Operations
// ============================================================================

void dim_runtime_print_i32(int32_t value) {
    printf("%d", value);
}

void dim_runtime_print_i64(int64_t value) {
    printf("%lld", (long long)value);
}

void dim_runtime_print_f32(float value) {
    printf("%f", value);
}

void dim_runtime_print_f64(double value) {
    printf("%lf", value);
}

void dim_runtime_print_bool(bool value) {
    printf("%s", value ? "true" : "false");
}

void dim_runtime_print_str(const char* str) {
    if (str) {
        printf("%s", str);
    }
}

void dim_runtime_println_str(const char* str) {
    if (str) {
        printf("%s\n", str);
    } else {
        printf("\n");
    }
}

void dim_runtime_panic(const char* message) {
    fprintf(stderr, "Dim: panic: %s\n", message ? message : "unknown error");
    exit(1);
}

// ============================================================================
// File I/O Operations
// ============================================================================

char* dim_runtime_read_file(const char* path) {
    if (!path) {
        char* empty = (char*)dim_alloc(1);
        empty[0] = '\0';
        return empty;
    }
    FILE* f = fopen(path, "rb");
    if (!f) {
        char* empty = (char*)dim_alloc(1);
        empty[0] = '\0';
        return empty;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) sz = 0;
    char* buf = (char*)dim_alloc((size_t)sz + 1);
    size_t read_n = sz > 0 ? fread(buf, 1, (size_t)sz, f) : 0;
    buf[read_n] = '\0';
    fclose(f);
    return buf;
}

void dim_runtime_write_file(const char* path, const char* content) {
    if (!path) return;
    FILE* f = fopen(path, "wb");
    if (!f) return;
    if (content) {
        fwrite(content, 1, strlen(content), f);
    }
    fclose(f);
}

int8_t dim_runtime_file_exists(const char* path) {
    if (!path) return 0;
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

// ============================================================================
// Math Operations
// ============================================================================

int32_t dim_runtime_abs_i32(int32_t x) {
    return x < 0 ? -x : x;
}

int32_t dim_runtime_min_i32(int32_t a, int32_t b) {
    return a < b ? a : b;
}

int32_t dim_runtime_max_i32(int32_t a, int32_t b) {
    return a > b ? a : b;
}

double dim_runtime_sin(double x) { return sin(x); }
double dim_runtime_cos(double x) { return cos(x); }
double dim_runtime_tan(double x) { return tan(x); }
double dim_runtime_sqrt(double x) { return sqrt(x); }
double dim_runtime_pow(double base, double exp_v) { return pow(base, exp_v); }
double dim_runtime_log(double x) { return log(x); }
double dim_runtime_log10(double x) { return log10(x); }
double dim_runtime_exp(double x) { return exp(x); }
double dim_runtime_floor(double x) { return floor(x); }
double dim_runtime_ceil(double x) { return ceil(x); }
double dim_runtime_round(double x) { return round(x); }
double dim_runtime_fabs(double x) { return fabs(x); }
double dim_runtime_PI(void) { return 3.14159265358979323846; }
double dim_runtime_E(void) { return 2.71828182845904523536; }

// ============================================================================
// String Operations
// ============================================================================

int32_t dim_runtime_str_len(const char* str) {
    if (!str) return 0;
    return (int32_t)strlen(str);
}

char* dim_runtime_str_concat(const char* a, const char* b) {
    if (!a) a = "";
    if (!b) b = "";
    size_t len_a = strlen(a);
    size_t len_b = strlen(b);
    char* result = dim_alloc(len_a + len_b + 1);
    memcpy(result, a, len_a);
    memcpy(result + len_a, b, len_b);
    result[len_a + len_b] = '\0';
    return result;
}

char* dim_runtime_str_substring(const char* str, int32_t start, int32_t len) {
    if (!str) return "";
    size_t str_len = strlen(str);
    if (start < 0) start = 0;
    if (start >= (int32_t)str_len) return "";
    if (len < 0) len = (int32_t)str_len - start;
    if (start + len > (int32_t)str_len) len = (int32_t)str_len - start;
    char* result = dim_alloc(len + 1);
    memcpy(result, str + start, len);
    result[len] = '\0';
    return result;
}

char* dim_runtime_str_to_upper(const char* str) {
    if (!str) return "";
    size_t len = strlen(str);
    char* result = dim_alloc(len + 1);
    for (size_t i = 0; i < len; i++) {
        char c = str[i];
        if (c >= 'a' && c <= 'z') {
            c = c - 'a' + 'A';
        }
        result[i] = c;
    }
    result[len] = '\0';
    return result;
}

char* dim_runtime_str_to_lower(const char* str) {
    if (!str) return "";
    size_t len = strlen(str);
    char* result = dim_alloc(len + 1);
    for (size_t i = 0; i < len; i++) {
        char c = str[i];
        if (c >= 'A' && c <= 'Z') {
            c = c - 'A' + 'a';
        }
        result[i] = c;
    }
    result[len] = '\0';
    return result;
}

char* dim_runtime_str_trim(const char* str) {
    if (!str) return "";
    const char* start = str;
    while (*start == ' ' || *start == '\t' || *start == '\n' || *start == '\r') {
        start++;
    }
    if (*start == '\0') return "";
    const char* end = str + strlen(str) - 1;
    while (end > start && (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r')) {
        end--;
    }
    size_t len = end - start + 1;
    char* result = dim_alloc(len + 1);
    memcpy(result, start, len);
    result[len] = '\0';
    return result;
}

// ============================================================================
// String Operations (Extended)
// ============================================================================

bool dim_runtime_str_contains(const char* str, const char* sub) {
    if (!str || !sub) return false;
    return strstr(str, sub) != NULL;
}

bool dim_runtime_str_starts_with(const char* str, const char* prefix) {
    if (!str || !prefix) return false;
    size_t prefix_len = strlen(prefix);
    if (strlen(str) < prefix_len) return false;
    return strncmp(str, prefix, prefix_len) == 0;
}

bool dim_runtime_str_ends_with(const char* str, const char* suffix) {
    if (!str || !suffix) return false;
    size_t str_len = strlen(str);
    size_t suffix_len = strlen(suffix);
    if (str_len < suffix_len) return false;
    return strcmp(str + str_len - suffix_len, suffix) == 0;
}

int32_t dim_runtime_str_index_of(const char* str, const char* sub) {
    if (!str || !sub) return -1;
    const char* result = strstr(str, sub);
    if (!result) return -1;
    return (int32_t)(result - str);
}

char* dim_runtime_str_replace(const char* str, const char* old, const char* new_str) {
    if (!str || !old || !new_str) return "";
    
    size_t old_len = strlen(old);
    size_t new_len = strlen(new_str);
    size_t str_len = strlen(str);
    
    // Count occurrences
    int count = 0;
    const char* p = str;
    while ((p = strstr(p, old)) != NULL) {
        count++;
        p += old_len;
    }
    
    if (count == 0) {
        char* result = dim_alloc(str_len + 1);
        memcpy(result, str, str_len + 1);
        return result;
    }
    
    size_t result_len = str_len + count * ((int)new_len - (int)old_len);
    char* result = dim_alloc(result_len + 1);
    
    char* dest = result;
    const char* src = str;
    while (*src) {
        const char* match = strstr(src, old);
        if (!match) {
            strcpy(dest, src);
            break;
        }
        size_t copy_len = match - src;
        memcpy(dest, src, copy_len);
        dest += copy_len;
        memcpy(dest, new_str, new_len);
        dest += new_len;
        src = match + old_len;
    }
    result[result_len] = '\0';
    return result;
}

int32_t dim_runtime_str_split(const char* str, const char* delim, char*** output) {
    if (!str || !delim || !output) return 0;
    
    char* str_copy = dim_alloc(strlen(str) + 1);
    strcpy(str_copy, str);
    
    int count = 0;
    size_t delim_len = strlen(delim);
    if (delim_len == 0) return 0;

    const char* p = str;
    while (*p) {
        const char* found = strstr(p, delim);
        count++;
        if (!found) break;
        p = found + delim_len;
    }

    *output = (char**)dim_alloc((size_t)count * sizeof(char*));

    int i = 0;
    p = str;
    while (*p && i < count) {
        const char* found = strstr(p, delim);
        size_t tok_len = found ? (size_t)(found - p) : strlen(p);
        (*output)[i] = (char*)dim_alloc(tok_len + 1);
        memcpy((*output)[i], p, tok_len);
        (*output)[i][tok_len] = '\0';
        i++;
        if (!found) break;
        p = found + delim_len;
    }

    return i;
}

char* dim_runtime_str_join(char** arr, int32_t count, const char* sep) {
    if (!arr || count <= 0) return "";
    if (!sep) sep = "";
    
    size_t sep_len = strlen(sep);
    size_t total_len = 0;
    
    for (int i = 0; i < count; i++) {
        if (arr[i]) total_len += strlen(arr[i]);
    }
    total_len += (count - 1) * sep_len;
    
    char* result = dim_alloc(total_len + 1);
    char* dest = result;
    
    for (int i = 0; i < count; i++) {
        if (i > 0 && sep_len > 0) {
            memcpy(dest, sep, sep_len);
            dest += sep_len;
        }
        if (arr[i]) {
            size_t len = strlen(arr[i]);
            memcpy(dest, arr[i], len);
            dest += len;
        }
    }
    *dest = '\0';
    return result;
}

char* dim_runtime_str_repeat(const char* str, int32_t count) {
    if (!str || count <= 0) return "";
    size_t len = strlen(str);
    if (len > 0 && (size_t)count > (SIZE_MAX - 1) / len) {
        dim_runtime_panic("string repeat size overflow");
    }
    size_t result_len = len * (size_t)count;
    char* result = dim_alloc(result_len + 1);
    for (int32_t i = 0; i < count; i++) {
        memcpy(result + (size_t)i * len, str, len);
    }
    result[result_len] = '\0';
    return result;
}

// ============================================================================
// Memory Management (Reference Counting)
// ============================================================================

typedef struct {
    int32_t ref_count;
    size_t size;
    _Alignas(16) char data[];
} DimRefCounted;

static DimRefCounted* dim_gc_rootset[1024];
static int32_t dim_gc_rootset_size = 0;

static inline DimRefCounted* dim_ref_header(void* ptr) {
    return (DimRefCounted*)((char*)ptr - offsetof(DimRefCounted, data));
}

void* dim_alloc_ref(size_t size) {
    if (size > SIZE_MAX - sizeof(DimRefCounted)) {
        dim_runtime_panic("reference-counted allocation size overflow");
    }
    DimRefCounted* rc = (DimRefCounted*)malloc(sizeof(DimRefCounted) + size);
    if (!rc) return NULL;
    rc->ref_count = 1;
    rc->size = size;
    if (size > 0) {
        memset(rc->data, 0, size);
    }
    return rc->data;
}

void dim_inc_ref(void* ptr) {
    if (!ptr) return;
    DimRefCounted* rc = dim_ref_header(ptr);
#if defined(__GNUC__) || defined(__clang__)
    __atomic_add_fetch(&rc->ref_count, 1, __ATOMIC_RELAXED);
#else
    rc->ref_count++;
#endif
}

void dim_dec_ref(void* ptr) {
    if (!ptr) return;
    DimRefCounted* rc = dim_ref_header(ptr);
#if defined(__GNUC__) || defined(__clang__)
    if (__atomic_sub_fetch(&rc->ref_count, 1, __ATOMIC_ACQ_REL) <= 0) {
        free(rc);
    }
#else
    rc->ref_count--;
    if (rc->ref_count <= 0) {
        free(rc);
    }
#endif
}

void dim_gc_register_root(void* ptr) {
    if (!ptr) return;
    if (dim_gc_rootset_size < 1024) {
        dim_gc_rootset[dim_gc_rootset_size++] = dim_ref_header(ptr);
    }
}

void dim_gc_collect(void) {
    // Roots are retained; clear transient root registration buffer.
    dim_gc_rootset_size = 0;
}

// ============================================================================
// Concurrency (Thread Pool)
// ============================================================================

typedef struct {
    void* (*func)(void*);
    void* arg;
    int32_t ready;
} DimTask;

static DimTask dim_task_queue[256];
static int32_t dim_task_queue_head = 0;
static int32_t dim_task_queue_tail = 0;
static volatile int32_t dim_shutdown = 0;

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static CRITICAL_SECTION dim_task_cs;
static CONDITION_VARIABLE dim_task_cv;
static INIT_ONCE dim_task_init_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK dim_task_init_cb(PINIT_ONCE once, PVOID param, PVOID* ctx) {
    (void)once; (void)param; (void)ctx;
    InitializeCriticalSection(&dim_task_cs);
    InitializeConditionVariable(&dim_task_cv);
    return TRUE;
}

static void dim_task_ensure_init(void) {
    InitOnceExecuteOnce(&dim_task_init_once, dim_task_init_cb, NULL, NULL);
}

static DWORD WINAPI dim_thread_worker_win(LPVOID arg) {
    (void)arg;
    dim_task_ensure_init();
    while (!dim_shutdown) {
        EnterCriticalSection(&dim_task_cs);
        while (dim_task_queue_head == dim_task_queue_tail && !dim_shutdown) {
            SleepConditionVariableCS(&dim_task_cv, &dim_task_cs, INFINITE);
        }
        if (dim_shutdown) {
            LeaveCriticalSection(&dim_task_cs);
            break;
        }
        DimTask task = dim_task_queue[dim_task_queue_head % 256];
        dim_task_queue_head++;
        LeaveCriticalSection(&dim_task_cs);
        if (task.func) {
            task.func(task.arg);
        }
    }
    return 0;
}

int32_t dim_thread_pool_init(int32_t num_threads) {
    static HANDLE threads[16];
    dim_task_ensure_init();
    dim_shutdown = 0;
    for (int i = 0; i < num_threads && i < 16; i++) {
        threads[i] = CreateThread(NULL, 0, dim_thread_worker_win, NULL, 0, NULL);
    }
    return num_threads;
}

void dim_thread_pool_submit(void* (*func)(void*), void* arg) {
    dim_task_ensure_init();
    EnterCriticalSection(&dim_task_cs);
    dim_task_queue[dim_task_queue_tail % 256].func = func;
    dim_task_queue[dim_task_queue_tail % 256].arg = arg;
    dim_task_queue_tail++;
    WakeConditionVariable(&dim_task_cv);
    LeaveCriticalSection(&dim_task_cs);
}

void dim_thread_pool_shutdown(void) {
    dim_task_ensure_init();
    EnterCriticalSection(&dim_task_cs);
    dim_shutdown = 1;
    WakeAllConditionVariable(&dim_task_cv);
    LeaveCriticalSection(&dim_task_cs);
}

// ============================================================================
// Async/Await Support
// ============================================================================

typedef struct {
    void* result;
    int32_t ready;
    CRITICAL_SECTION mutex;
    CONDITION_VARIABLE cond;
} DimFuture;

DimFuture* dim_future_new(void) {
    DimFuture* f = (DimFuture*)malloc(sizeof(DimFuture));
    if (!f) return NULL;
    f->result = NULL;
    f->ready = 0;
    InitializeCriticalSection(&f->mutex);
    InitializeConditionVariable(&f->cond);
    return f;
}

void dim_future_await(DimFuture* f) {
    if (!f) return;
    EnterCriticalSection(&f->mutex);
    while (!f->ready) {
        SleepConditionVariableCS(&f->cond, &f->mutex, INFINITE);
    }
    LeaveCriticalSection(&f->mutex);
}

void dim_future_resolve(DimFuture* f, void* result) {
    if (!f) return;
    EnterCriticalSection(&f->mutex);
    f->result = result;
    f->ready = 1;
    WakeConditionVariable(&f->cond);
    LeaveCriticalSection(&f->mutex);
}

#else
#include <pthread.h>

static pthread_mutex_t dim_task_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t dim_task_cond = PTHREAD_COND_INITIALIZER;

void* dim_thread_worker(void* arg) {
    (void)arg;
    while (!dim_shutdown) {
        pthread_mutex_lock(&dim_task_mutex);
        while (dim_task_queue_head == dim_task_queue_tail && !dim_shutdown) {
            pthread_cond_wait(&dim_task_cond, &dim_task_mutex);
        }
        if (dim_shutdown) {
            pthread_mutex_unlock(&dim_task_mutex);
            break;
        }
        DimTask task = dim_task_queue[dim_task_queue_head % 256];
        dim_task_queue_head++;
        pthread_mutex_unlock(&dim_task_mutex);
        if (task.func) {
            task.func(task.arg);
        }
    }
    return NULL;
}

int32_t dim_thread_pool_init(int32_t num_threads) {
    static pthread_t threads[16];
    for (int i = 0; i < num_threads && i < 16; i++) {
        pthread_create(&threads[i], NULL, dim_thread_worker, NULL);
    }
    return num_threads;
}

void dim_thread_pool_submit(void* (*func)(void*), void* arg) {
    pthread_mutex_lock(&dim_task_mutex);
    dim_task_queue[dim_task_queue_tail % 256].func = func;
    dim_task_queue[dim_task_queue_tail % 256].arg = arg;
    dim_task_queue_tail++;
    pthread_cond_signal(&dim_task_cond);
    pthread_mutex_unlock(&dim_task_mutex);
}

void dim_thread_pool_shutdown(void) {
    dim_shutdown = 1;
    pthread_cond_broadcast(&dim_task_cond);
}

// ============================================================================
// Async/Await Support
// ============================================================================

typedef struct {
    void* result;
    int32_t ready;
    pthread_mutex_t mutex;
    pthread_cond_t cond;
} DimFuture;

DimFuture* dim_future_new(void) {
    DimFuture* f = (DimFuture*)malloc(sizeof(DimFuture));
    if (!f) return NULL;
    f->result = NULL;
    f->ready = 0;
    pthread_mutex_init(&f->mutex, NULL);
    pthread_cond_init(&f->cond, NULL);
    return f;
}

void dim_future_await(DimFuture* f) {
    if (!f) return;
    pthread_mutex_lock(&f->mutex);
    while (!f->ready) {
        pthread_cond_wait(&f->cond, &f->mutex);
    }
    pthread_mutex_unlock(&f->mutex);
}

void dim_future_resolve(DimFuture* f, void* result) {
    if (!f) return;
    pthread_mutex_lock(&f->mutex);
    f->result = result;
    f->ready = 1;
    pthread_cond_signal(&f->cond);
    pthread_mutex_unlock(&f->mutex);
}
#endif

// ============================================================================
// AI/ML Runtime
// ============================================================================

// Stub for AI prompt calls - would integrate with actual AI APIs
void* dim_runtime_prompt_call(void* prompt_ref, void* input, bool deterministic) {
    // In a real implementation, this would call an AI API
    // For now, return a stub result
    return NULL;
}

// ============================================================================
// Startup
// ============================================================================

// Main entry point wrapper
int dim_runtime_main(int (*user_main)(void), int argc, char** argv) {
    (void)argc;
    (void)argv;
    return user_main();
}
