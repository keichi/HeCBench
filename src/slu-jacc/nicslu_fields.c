/* Accessors for the SNicsLU fields main.jl reads; compiled into libnicslu.so
   together with NICSLU and slu-cuda/src/preprocess.cpp (see nicslu_lib() in main.jl). */
#include <stddef.h>
#include "nicslu.h"

size_t slu_sizeof(void) { return sizeof(SNicsLU); }
unsigned slu_n(SNicsLU *s) { return s->n; }
unsigned slu_nnz(SNicsLU *s) { return s->nnz; }
unsigned slu_cfgi(SNicsLU *s, int i) { return s->cfgi[i]; }

void *slu_ptr(SNicsLU *s, int which)
{
  switch (which) {
    case 0: return s->col_perm;
    case 1: return s->row_perm_inv;
    case 2: return s->pivot;
    case 3: return s->col_scale_perm;
    case 4: return s->row_scale;
  }
  return NULL;
}
