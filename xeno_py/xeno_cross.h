/*
 * xeno_cross.h — Noyau XENO-CPU v7 Cross-Platform (Windows + Linux) avec Assembleur x86_64 Adaptatif
 *
 * Compilation Windows (MSYS2 / MinGW-w64) en DLL pour Python/C++/Unreal :
 *   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp -shared xeno_lib.c -o xeno_core.dll -lm
 * Compilation Windows en EXE :
 *   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp xeno_lib.c -o xeno_test.exe -lm
 * Compilation Linux :
 *   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp xeno_lib.c -o xeno_test -lm
 */
#ifndef XENO_CROSS_H
#define XENO_CROSS_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include <omp.h>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #include <malloc.h>
  #define XENO_API __declspec(dllexport)
  static inline void *xeno_alloc(size_t align, size_t sz) { return _aligned_malloc((sz + align - 1) & ~(align - 1), align); }
  static inline void  xeno_free(void *p) { _aligned_free(p); }
  static inline double xeno_now_sec(void) {
      LARGE_INTEGER freq, cnt;
      QueryPerformanceFrequency(&freq);
      QueryPerformanceCounter(&cnt);
      return (double)cnt.QuadPart / (double)freq.QuadPart;
  }
#else
  #include <time.h>
  #define XENO_API __attribute__((visibility("default")))
  static inline void *xeno_alloc(size_t align, size_t sz) { return aligned_alloc(align, (sz + align - 1) & ~(align - 1)); }
  static inline void  xeno_free(void *p) { free(p); }
  static inline double xeno_now_sec(void) {
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      return ts.tv_sec + ts.tv_nsec * 1e-9;
  }
#endif

#define XENO_V7_BLK 16384
typedef struct { uint8_t lut16[16]; uint32_t n_exc, exc_off, total_bytes; } __attribute__((packed)) XenoV7Hdr;
typedef struct { uint16_t idx; uint8_t exp_val; } __attribute__((packed)) XenoV7Exc;

static inline uint16_t xeno_f32_to_bf16(float f) { uint32_t u; memcpy(&u,&f,4); u+=0x7FFF+((u>>16)&1); return (uint16_t)(u>>16); }
static inline float    xeno_bf16_to_f32(uint16_t b) { uint32_t u=(uint32_t)b<<16; float f; memcpy(&f,&u,4); return f; }

static inline size_t xeno_v7_enc_blk(const uint16_t *restrict w, uint8_t *restrict out, const uint8_t lut16[16], const __m256i vl[15]) {
    XenoV7Hdr *h=(XenoV7Hdr*)out; memcpy(h->lut16,lut16,16);
    uint8_t *nib=out+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2); XenoV7Exc *ex=(XenoV7Exc*)(sm+XENO_V7_BLK); uint32_t ne=0;
    const __m256i mff=_mm256_set1_epi16(0x00FF),m80=_mm256_set1_epi16(0x0080),m7f=_mm256_set1_epi16(0x007F),v15=_mm256_set1_epi8(15);
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        __m256i w0=_mm256_loadu_si256((const __m256i*)(w+i)), w1=_mm256_loadu_si256((const __m256i*)(w+i+16));
        __m256i e32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(_mm256_srli_epi16(w0,7),mff),_mm256_and_si256(_mm256_srli_epi16(w1,7),mff)),0xD8);
        __m256i s32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w0,8),m80),_mm256_and_si256(w0,m7f)),_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w1,8),m80),_mm256_and_si256(w1,m7f))),0xD8);
        _mm256_storeu_si256((__m256i*)(sm+i),s32); __m256i mt=_mm256_setzero_si256(), ac=_mm256_setzero_si256();
        #pragma GCC unroll 15
        for(int k=0;k<15;k++){ __m256i eq=_mm256_cmpeq_epi8(e32,vl[k]); mt=_mm256_or_si256(mt,eq); ac=_mm256_or_si256(ac,_mm256_and_si256(eq,_mm256_set1_epi8((char)k))); }
        __m256i cd=_mm256_or_si256(ac,_mm256_andnot_si256(mt,v15)); uint32_t em=(uint32_t)(~_mm256_movemask_epi8(mt));
        if(__builtin_expect(em!=0,0)){ uint8_t te[32]; _mm256_storeu_si256((__m256i*)te,e32); while(em){ int b=__builtin_ctz(em); ex[ne].idx=(uint16_t)(i+b); ex[ne].exp_val=te[b]; ne++; em&=em-1; } }
        _mm_storeu_si128((__m128i*)(nib+(i>>1)), _mm_or_si128(_mm256_castsi256_si128(cd), _mm_slli_epi16(_mm256_extracti128_si256(cd,1),4)));
    }
    h->n_exc=ne; h->exc_off=(uint32_t)(sizeof(XenoV7Hdr)+(XENO_V7_BLK/2)+XENO_V7_BLK); h->total_bytes=h->exc_off+ne*(uint32_t)sizeof(XenoV7Exc); return h->total_bytes;
}

// Décodeur ASM x86_64 écrit à la main (GCC/Clang/MinGW ; repli intrinsics AVX2 sinon).
// non_temporal : >16 MiB (DRAM) -> vmovntdq + prefetcht0 (0 RFO) ; sinon vmovdqu (cache L3).
static inline void xeno_v7_dec_blk_fast(const uint8_t *restrict in, uint16_t *restrict wo, int non_temporal) {
    const XenoV7Hdr *h=(const XenoV7Hdr*)in; const uint8_t *nib=in+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2);
#if defined(__GNUC__) || defined(__clang__)
    static const uint8_t  __attribute__((aligned(32))) c_m0f[16] = {15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15};
    static const uint16_t __attribute__((aligned(32))) c_m80[16] = {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80};
    static const uint16_t __attribute__((aligned(32))) c_m7f[16] = {0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F};
    uint64_t cnt=XENO_V7_BLK/32; uint8_t *ob=(uint8_t*)wo; const uint8_t *np=nib,*sp=sm;
    if (non_temporal && (((uintptr_t)wo & 31u) == 0)) {
        __asm__ volatile (
            "vbroadcasti128 (%[lut]),%%ymm0\n\tvmovdqa (%[m0f]),%%xmm1\n\tvmovdqa (%[m80]),%%ymm2\n\tvmovdqa (%[m7f]),%%ymm3\n\t.p2align 4\n\t1:\n\t"
            "prefetcht0 256(%[nib])\n\tprefetcht0 512(%[sm])\n\t"
            "vmovdqu (%[nib]),%%xmm4\n\tvpsrlw $4,%%xmm4,%%xmm5\n\tvpand %%xmm1,%%xmm4,%%xmm4\n\tvpand %%xmm1,%%xmm5,%%xmm5\n\t"
            "vinserti128 $1,%%xmm5,%%ymm4,%%ymm4\n\tvpshufb %%ymm4,%%ymm0,%%ymm4\n\t"
            "vpmovzxbw %%xmm4,%%ymm5\n\tvextracti128 $1,%%ymm4,%%xmm4\n\tvpmovzxbw %%xmm4,%%ymm6\n\t"
            "vpmovzxbw (%[sm]),%%ymm7\n\tvpmovzxbw 16(%[sm]),%%ymm8\n\t"
            "vpand %%ymm2,%%ymm7,%%ymm9\n\tvpsllw $8,%%ymm9,%%ymm9\n\tvpand %%ymm3,%%ymm7,%%ymm7\n\tvpsllw $7,%%ymm5,%%ymm5\n\tvpor %%ymm7,%%ymm5,%%ymm5\n\tvpor %%ymm9,%%ymm5,%%ymm5\n\t"
            "vpand %%ymm2,%%ymm8,%%ymm10\n\tvpsllw $8,%%ymm10,%%ymm10\n\tvpand %%ymm3,%%ymm8,%%ymm8\n\tvpsllw $7,%%ymm6,%%ymm6\n\tvpor %%ymm8,%%ymm6,%%ymm6\n\tvpor %%ymm10,%%ymm6,%%ymm6\n\t"
            "vmovntdq %%ymm5,(%[out])\n\tvmovntdq %%ymm6,32(%[out])\n\t"
            "add $16,%[nib]\n\tadd $32,%[sm]\n\tadd $64,%[out]\n\tdec %[cnt]\n\tjnz 1b\n\t"
            : [nib]"+r"(np),[sm]"+r"(sp),[out]"+r"(ob),[cnt]"+r"(cnt)
            : [lut]"r"(h->lut16),[m0f]"r"(c_m0f),[m80]"r"(c_m80),[m7f]"r"(c_m7f)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","cc","memory");
        _mm_sfence();
    } else {
        __asm__ volatile (
            "vbroadcasti128 (%[lut]),%%ymm0\n\tvmovdqa (%[m0f]),%%xmm1\n\tvmovdqa (%[m80]),%%ymm2\n\tvmovdqa (%[m7f]),%%ymm3\n\t.p2align 4\n\t1:\n\t"
            "vmovdqu (%[nib]),%%xmm4\n\tvpsrlw $4,%%xmm4,%%xmm5\n\tvpand %%xmm1,%%xmm4,%%xmm4\n\tvpand %%xmm1,%%xmm5,%%xmm5\n\t"
            "vinserti128 $1,%%xmm5,%%ymm4,%%ymm4\n\tvpshufb %%ymm4,%%ymm0,%%ymm4\n\t"
            "vpmovzxbw %%xmm4,%%ymm5\n\tvextracti128 $1,%%ymm4,%%xmm4\n\tvpmovzxbw %%xmm4,%%ymm6\n\t"
            "vpmovzxbw (%[sm]),%%ymm7\n\tvpmovzxbw 16(%[sm]),%%ymm8\n\t"
            "vpand %%ymm2,%%ymm7,%%ymm9\n\tvpsllw $8,%%ymm9,%%ymm9\n\tvpand %%ymm3,%%ymm7,%%ymm7\n\tvpsllw $7,%%ymm5,%%ymm5\n\tvpor %%ymm7,%%ymm5,%%ymm5\n\tvpor %%ymm9,%%ymm5,%%ymm5\n\t"
            "vpand %%ymm2,%%ymm8,%%ymm10\n\tvpsllw $8,%%ymm10,%%ymm10\n\tvpand %%ymm3,%%ymm8,%%ymm8\n\tvpsllw $7,%%ymm6,%%ymm6\n\tvpor %%ymm8,%%ymm6,%%ymm6\n\tvpor %%ymm10,%%ymm6,%%ymm6\n\t"
            "vmovdqu %%ymm5,(%[out])\n\tvmovdqu %%ymm6,32(%[out])\n\t"
            "add $16,%[nib]\n\tadd $32,%[sm]\n\tadd $64,%[out]\n\tdec %[cnt]\n\tjnz 1b\n\t"
            : [nib]"+r"(np),[sm]"+r"(sp),[out]"+r"(ob),[cnt]"+r"(cnt)
            : [lut]"r"(h->lut16),[m0f]"r"(c_m0f),[m80]"r"(c_m80),[m7f]"r"(c_m7f)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","cc","memory");
    }
#else
    (void)non_temporal;
    __m256i lut=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)h->lut16));
    const __m128i m0f=_mm_set1_epi8(0x0F); const __m256i m80=_mm256_set1_epi16(0x0080), m7f=_mm256_set1_epi16(0x007F);
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        __m128i nb=_mm_loadu_si128((const __m128i*)(nib+(i>>1)));
        __m256i e32=_mm256_shuffle_epi8(lut,_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nb,4),m0f),_mm_and_si128(nb,m0f)));
        __m256i s32=_mm256_loadu_si256((const __m256i*)(sm+i));
        __m256i el=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(e32)), eh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(e32,1));
        __m256i sl=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(s32)), sh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(s32,1));
        _mm256_storeu_si256((__m256i*)(wo+i), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl,m80),8),_mm256_or_si256(_mm256_slli_epi16(el,7),_mm256_and_si256(sl,m7f))));
        _mm256_storeu_si256((__m256i*)(wo+i+16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sh,m80),8),_mm256_or_si256(_mm256_slli_epi16(eh,7),_mm256_and_si256(sh,m7f))));
    }
#endif
    if(__builtin_expect(h->n_exc>0,0)){ const XenoV7Exc *ex=(const XenoV7Exc*)(in+h->exc_off); for(uint32_t k=0;k<h->n_exc;k++){ uint16_t id=ex[k].idx,s=sm[id]; wo[id]=(uint16_t)(((s&0x80)<<8)|((uint16_t)ex[k].exp_val<<7)|(s&0x7F)); } }
}

// API DLL/SO callable depuis Python ctypes / C++ / Unreal / Rust
XENO_API size_t xeno_compress_bf16(const uint16_t *w, size_t n_weights, uint8_t *out_buf, size_t *offsets_out) {
    size_t nblk = n_weights / XENO_V7_BLK;
    uint32_t cnt[256]={0}; size_t samp = n_weights>262144?262144:n_weights;
    for(size_t i=0;i<samp;i++) cnt[(w[i]>>7)&0xFF]++;
    uint8_t lut[16]={0}; __m256i vl[15];
    for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut[k]=(uint8_t)b; vl[k]=_mm256_set1_epi8((char)b); cnt[b]=0; }
    size_t stride=sizeof(XenoV7Hdr)+XENO_V7_BLK/2+XENO_V7_BLK*4; // pire cas: chaque u16 une exception (3 o)
	uint8_t *tmp=xeno_alloc(64, nblk*stride); size_t *sz=malloc(nblk*sizeof(size_t));
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<nblk;b++) sz[b]=xeno_v7_enc_blk(w+b*XENO_V7_BLK, tmp+b*stride, lut, vl);
    size_t tot=0; for(size_t b=0;b<nblk;b++){ offsets_out[b]=tot; memcpy(out_buf+tot, tmp+b*stride, sz[b]); tot+=sz[b]; }
    xeno_free(tmp); free(sz); return tot;
}

XENO_API void xeno_decompress_bf16(const uint8_t *in_buf, const size_t *offsets, size_t n_weights, uint16_t *w_out) {
    size_t nblk = n_weights / XENO_V7_BLK;
    int nt = ((n_weights * 2) > (16ULL * 1024 * 1024)) ? 1 : 0; // Adaptatif L3 vs Non-Temporal DRAM
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<nblk;b++) xeno_v7_dec_blk_fast(in_buf + offsets[b], w_out + b*XENO_V7_BLK, nt);
}
#endif
