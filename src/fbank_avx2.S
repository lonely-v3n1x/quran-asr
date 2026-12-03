/*
 * x86-64 AVX2 + FMA assembly kernels for Quran ASR:
 *   1. fbank_fft256_avx2   : 256-point double-precision in-place radix-2 FFT
 *   2. fbank_mel_dot_avx2  : 80-bin sparse double-precision mel filterbank dot product
 *   3. qasr_argmax_f32_avx2: 8-wide float32 argmax preserving first-index tie-breaking
 *
 * ABI: System V AMD64 (Linux x86-64).
 */

#if defined(__x86_64__) || defined(_M_X64)

.section .rodata
.align 32
.Lsign_ppmm:
    .double  1.0,  1.0, -1.0, -1.0
.Lsign_pmmp:
    .double  1.0, -1.0, -1.0,  1.0
.Linit_idxs:
    .long 0, 1, 2, 3, 4, 5, 6, 7
.Leight_vec:
    .long 8, 8, 8, 8, 8, 8, 8, 8

.text

/* -------------------------------------------------------------------------
 * void fbank_fft256_avx2(double* re, double* im,
 *                        const double* tw_re, const double* tw_im)
 *
 * rdi = re (32-byte aligned, 256 doubles)
 * rsi = im (32-byte aligned, 256 doubles)
 * rdx = tw_re (32-byte aligned, stage half starts at offset half*8)
 * rcx = tw_im (32-byte aligned, stage half starts at offset half*8)
 * ------------------------------------------------------------------------- */
.globl fbank_fft256_avx2
.type fbank_fft256_avx2, @function
fbank_fft256_avx2:
    /* Stage len = 2 (half = 1, w = 1): 256 doubles in 64 ymm vectors */
    xorl    %eax, %eax
.Lstage2_loop:
    vmovupd (%rdi,%rax), %ymm0
    vpermilpd $0x5, %ymm0, %ymm1
    vaddpd  %ymm1, %ymm0, %ymm2
    vsubpd  %ymm0, %ymm1, %ymm3
    vblendpd $0xa, %ymm3, %ymm2, %ymm0
    vmovupd %ymm0, (%rdi,%rax)

    vmovupd (%rsi,%rax), %ymm4
    vpermilpd $0x5, %ymm4, %ymm5
    vaddpd  %ymm5, %ymm4, %ymm6
    vsubpd  %ymm4, %ymm5, %ymm7
    vblendpd $0xa, %ymm7, %ymm6, %ymm4
    vmovupd %ymm4, (%rsi,%rax)

    addq    $32, %rax
    cmpq    $2048, %rax
    jb      .Lstage2_loop

    /* Stage len = 4 (half = 2, w = {1, -i}): 64 groups of 4 doubles */
    vmovapd .Lsign_ppmm(%rip), %ymm8
    vmovapd .Lsign_pmmp(%rip), %ymm9
    xorl    %eax, %eax
.Lstage4_loop:
    vmovupd (%rdi,%rax), %ymm0              /* [re0, re1, re2, re3] */
    vmovupd (%rsi,%rax), %ymm1              /* [im0, im1, im2, im3] */

    vperm2f128 $0x00, %ymm0, %ymm0, %ymm2  /* [re0, re1, re0, re1] */
    vperm2f128 $0x00, %ymm1, %ymm1, %ymm3  /* [im0, im1, im0, im1] */
    vperm2f128 $0x11, %ymm0, %ymm0, %ymm4  /* [re2, re3, re2, re3] */
    vperm2f128 $0x11, %ymm1, %ymm1, %ymm5  /* [im2, im3, im2, im3] */

    vblendpd $0xa, %ymm5, %ymm4, %ymm6      /* [re2, im3, re2, im3] */
    vblendpd $0xa, %ymm4, %ymm5, %ymm7      /* [im2, re3, im2, re3] */

    vfmadd231pd %ymm8, %ymm6, %ymm2         /* [re0+re2, re1+im3, re0-re2, re1-im3] */
    vfmadd231pd %ymm9, %ymm7, %ymm3         /* [im0+im2, im1-re3, im0-im2, im1+re3] */

    vmovupd %ymm2, (%rdi,%rax)
    vmovupd %ymm3, (%rsi,%rax)

    addq    $32, %rax
    cmpq    $2048, %rax
    jb      .Lstage4_loop

    /* General stages: half = 4, 8, 16, 32, 64, 128 (len = 8..256) */
    pushq   %rbx
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15

    movq    $32, %r8                        /* half_bytes = 4 * 8 */
.Lstage_loop:
    leaq    (%rdx,%r8), %r9                 /* tw_stage_re = tw_re + half */
    leaq    (%rcx,%r8), %r10                /* tw_stage_im = tw_im + half */
    leaq    (%r8,%r8), %r11                 /* len_bytes = 2 * half_bytes */
    xorl    %eax, %eax                      /* i_bytes = 0 */

.Louter_i:
    leaq    (%rdi,%rax), %rbx               /* u_re_ptr = re + i_bytes */
    leaq    (%rsi,%rax), %r12               /* u_im_ptr = im + i_bytes */
    leaq    (%rbx,%r8), %r14                /* b_re_ptr = u_re_ptr + half_bytes */
    leaq    (%r12,%r8), %r15                /* b_im_ptr = u_im_ptr + half_bytes */
    xorl    %r13d, %r13d                    /* j_bytes = 0 */

.Linner_j:
    vmovupd (%rbx,%r13), %ymm0              /* u_re */
    vmovupd (%r12,%r13), %ymm1              /* u_im */
    vmovupd (%r14,%r13), %ymm2              /* b_re */
    vmovupd (%r15,%r13), %ymm3              /* b_im */
    vmovupd (%r9,%r13),  %ymm4              /* w_re */
    vmovupd (%r10,%r13), %ymm5              /* w_im */

    vmulpd  %ymm5, %ymm3, %ymm6             /* b_im * w_im */
    vfmsub231pd %ymm4, %ymm2, %ymm6         /* v_re = b_re * w_re - b_im * w_im */

    vmulpd  %ymm4, %ymm3, %ymm7             /* b_im * w_re */
    vfmadd231pd %ymm5, %ymm2, %ymm7         /* v_im = b_re * w_im + b_im * w_re */

    vaddpd  %ymm6, %ymm0, %ymm8             /* u_re + v_re */
    vsubpd  %ymm6, %ymm0, %ymm9             /* u_re - v_re */
    vaddpd  %ymm7, %ymm1, %ymm10            /* u_im + v_im */
    vsubpd  %ymm7, %ymm1, %ymm11            /* u_im - v_im */

    vmovupd %ymm8,  (%rbx,%r13)
    vmovupd %ymm9,  (%r14,%r13)
    vmovupd %ymm10, (%r12,%r13)
    vmovupd %ymm11, (%r15,%r13)

    addq    $32, %r13
    cmpq    %r8, %r13
    jb      .Linner_j

    addq    %r11, %rax
    cmpq    $2048, %rax
    jb      .Louter_i

    addq    %r8, %r8                        /* half_bytes *= 2 */
    cmpq    $2048, %r8
    jb      .Lstage_loop

    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbx
    vzeroupper
    ret
.size fbank_fft256_avx2, .-fbank_fft256_avx2

/* -------------------------------------------------------------------------
 * void fbank_mel_dot_avx2(const double* power, const double* mel_weights,
 *                         const uint16_t* mel_start, const uint16_t* mel_len4,
 *                         const uint16_t* mel_woff, double* out_energies)
 *
 * rdi = power (257 doubles + 4 trailing zeros)
 * rsi = mel_weights (32-byte aligned)
 * rdx = mel_start[80]
 * rcx = mel_len4[80] (multiples of 4, >= 4)
 * r8  = mel_woff[80]
 * r9  = out_energies[80]
 * ------------------------------------------------------------------------- */
.globl fbank_mel_dot_avx2
.type fbank_mel_dot_avx2, @function
fbank_mel_dot_avx2:
    pushq   %rbx
    xorl    %r10d, %r10d                    /* mb = 0 */

.Lmel_outer:
    movzwq  (%rdx,%r10,2), %rax             /* start_bin */
    leaq    (%rdi,%rax,8), %r11             /* p_ptr = power + start_bin */
    movzwq  (%r8,%r10,2), %rax              /* woff */
    leaq    (%rsi,%rax,8), %rax             /* w_ptr = mel_weights + woff */
    movzwl  (%rcx,%r10,2), %ebx             /* len4 */

    vxorpd  %ymm0, %ymm0, %ymm0
.Lmel_inner:
    vmovupd (%r11), %ymm1
    vmovupd (%rax), %ymm2
    vfmadd231pd %ymm2, %ymm1, %ymm0
    addq    $32, %r11
    addq    $32, %rax
    subl    $4, %ebx
    jnz     .Lmel_inner

    /* Horizontal sum of ymm0 -> xmm0 */
    vextractf128 $1, %ymm0, %xmm1
    vaddpd  %xmm1, %xmm0, %xmm0
    vpermilpd $0x1, %xmm0, %xmm1
    vaddsd  %xmm1, %xmm0, %xmm0
    vmovsd  %xmm0, (%r9,%r10,8)

    incq    %r10
    cmpq    $80, %r10
    jb      .Lmel_outer

    popq    %rbx
    vzeroupper
    ret
.size fbank_mel_dot_avx2, .-fbank_mel_dot_avx2

/* -------------------------------------------------------------------------
 * int qasr_argmax_f32_avx2(const float* data, int n)
 *
 * rdi = data
 * esi = n
 * Returns smallest index of maximum element (exact first-occurrence tie rule).
 * ------------------------------------------------------------------------- */
.globl qasr_argmax_f32_avx2
.type qasr_argmax_f32_avx2, @function
qasr_argmax_f32_avx2:
    cmpl    $1, %esi
    jg      .Largmax_gt1
    xorl    %eax, %eax
    ret

.Largmax_gt1:
    cmpl    $8, %esi
    jl      .Largmax_scalar_only

    vmovups (%rdi), %ymm0                   /* best_vals */
    vmovdqa .Linit_idxs(%rip), %ymm1        /* best_idxs = [0..7] */
    vmovdqa .Leight_vec(%rip), %ymm3        /* step = [8..8] */
    vpaddd  %ymm3, %ymm1, %ymm2             /* cur_idxs = [8..15] */

    movl    $8, %eax                        /* i = 8 */
    movl    %esi, %ecx
    andl    $-8, %ecx                       /* limit = n & ~7 */
    cmpl    %ecx, %eax
    jge     .Largmax_reduce

.Largmax_vec_loop:
    vmovups (%rdi,%rax,4), %ymm4
    vcmpgtps %ymm0, %ymm4, %ymm5            /* mask = (vals > best_vals) */
    vblendvps %ymm5, %ymm4, %ymm0, %ymm0
    vblendvps %ymm5, %ymm2, %ymm1, %ymm1
    vpaddd  %ymm3, %ymm2, %ymm2
    addl    $8, %eax
    cmpl    %ecx, %eax
    jl      .Largmax_vec_loop

.Largmax_reduce:
    /* 8 -> 4 lanes: pick b iff (vb > va) || (vb == va && ib < ia) */
    vextractf128 $1, %ymm0, %xmm4
    vextracti128 $1, %ymm1, %xmm5
    vcmpgtps %xmm0, %xmm4, %xmm6
    vcmpeqps %xmm0, %xmm4, %xmm7
    vpcmpgtd %xmm5, %xmm1, %xmm8
    vpand   %xmm8, %xmm7, %xmm7
    vpor    %xmm7, %xmm6, %xmm6
    vblendvps %xmm6, %xmm4, %xmm0, %xmm0
    vblendvps %xmm6, %xmm5, %xmm1, %xmm1

    /* 4 -> 2 lanes */
    vpermilps $0x4e, %xmm0, %xmm4
    vpshufd  $0x4e, %xmm1, %xmm5
    vcmpgtps %xmm0, %xmm4, %xmm6
    vcmpeqps %xmm0, %xmm4, %xmm7
    vpcmpgtd %xmm5, %xmm1, %xmm8
    vpand   %xmm8, %xmm7, %xmm7
    vpor    %xmm7, %xmm6, %xmm6
    vblendvps %xmm6, %xmm4, %xmm0, %xmm0
    vblendvps %xmm6, %xmm5, %xmm1, %xmm1

    /* 2 -> 1 lane */
    vpermilps $0x01, %xmm0, %xmm4
    vpshufd  $0x01, %xmm1, %xmm5
    vcmpgtps %xmm0, %xmm4, %xmm6
    vcmpeqps %xmm0, %xmm4, %xmm7
    vpcmpgtd %xmm5, %xmm1, %xmm8
    vpand   %xmm8, %xmm7, %xmm7
    vpor    %xmm7, %xmm6, %xmm6
    vblendvps %xmm6, %xmm4, %xmm0, %xmm0
    vblendvps %xmm6, %xmm5, %xmm1, %xmm1

    vmovd   %xmm1, %edx                     /* best_idx */
    jmp     .Largmax_tail_check

.Largmax_scalar_only:
    vmovss  (%rdi), %xmm0                   /* best_val = data[0] */
    xorl    %edx, %edx                      /* best_idx = 0 */
    movl    $1, %eax                        /* i = 1 */

.Largmax_tail_check:
    cmpl    %esi, %eax
    jge     .Largmax_done

.Largmax_tail_loop:
    vmovss  (%rdi,%rax,4), %xmm4
    vucomiss %xmm0, %xmm4
    jbe     .Largmax_tail_next              /* skip if data[i] <= best_val or NaN */
    vmovaps %xmm4, %xmm0
    movl    %eax, %edx
.Largmax_tail_next:
    incl    %eax
    cmpl    %esi, %eax
    jl      .Largmax_tail_loop

.Largmax_done:
    movl    %edx, %eax
    vzeroupper
    ret
.size qasr_argmax_f32_avx2, .-qasr_argmax_f32_avx2

.section .note.GNU-stack,"",@progbits

#endif /* __x86_64__ */
