/* cblas_sgemm over libxsmm_sgemm, so the bench can load it. Row-major A*B is column-major B^T*A^T with the sides swapped. */
#include <stdio.h>
#include <stdlib.h>
extern void libxsmm_sgemm(const char*, const char*, const int*, const int*, const int*, const float*, const float*, const int*, const float*, const int*, const float*, float*, const int*);
void cblas_sgemm(int order, int ta, int tb, int m, int n, int k, float alpha, const float* a, int lda, const float* b, int ldb, float beta, float* c, int ldc) {
  if (order != 101 || ta != 111 || tb != 111) abort();
  libxsmm_sgemm("N", "N", &n, &m, &k, &alpha, b, &ldb, a, &lda, &beta, c, &ldc);
}
void cblas_sgemv(void) { abort(); }
/* Reached only if libxsmm refuses a shape and falls back to a BLAS: then the row would not be libxsmm's. */
void sgemm_(void) { fprintf(stderr, "FALLBACK\n"); abort(); }
