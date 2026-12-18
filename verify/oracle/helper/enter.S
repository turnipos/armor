// Armor oracle trampoline (x86-64, runs under Rosetta).
// armor_enter loads the guest state from g_in_* and jumps to g_code_entry.
// The case code is followed by `jmp [rip+0]; .quad armor_exit`, which stores
// the guest state into g_out_* and returns to armor_enter's caller.
// Only RIP-relative addressing is used, so no guest register is clobbered.
.intel_syntax noprefix

.data
.p2align 4
.globl _g_in_gpr, _g_in_rflags, _g_in_xmm, _g_in_mxcsr
.globl _g_out_gpr, _g_out_rflags, _g_out_xmm, _g_out_mxcsr, _g_code_entry
_g_in_gpr:     .space 128
_g_in_rflags:  .quad 0
_g_in_xmm:     .space 256
_g_in_mxcsr:   .long 0, 0
_g_out_gpr:    .space 128
_g_out_rflags: .quad 0
_g_out_xmm:    .space 256
_g_out_mxcsr:  .long 0, 0
_g_code_entry: .quad 0
_g_host_rsp:   .quad 0
_g_host_mxcsr: .long 0, 0
_g_scratch:    .space 64
_g_scratch_top:

.text
.globl _armor_enter
_armor_enter:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [rip + _g_host_rsp], rsp
    stmxcsr [rip + _g_host_mxcsr]
    ldmxcsr [rip + _g_in_mxcsr]
    movdqu xmm0,  [rip + _g_in_xmm + 0x00]
    movdqu xmm1,  [rip + _g_in_xmm + 0x10]
    movdqu xmm2,  [rip + _g_in_xmm + 0x20]
    movdqu xmm3,  [rip + _g_in_xmm + 0x30]
    movdqu xmm4,  [rip + _g_in_xmm + 0x40]
    movdqu xmm5,  [rip + _g_in_xmm + 0x50]
    movdqu xmm6,  [rip + _g_in_xmm + 0x60]
    movdqu xmm7,  [rip + _g_in_xmm + 0x70]
    movdqu xmm8,  [rip + _g_in_xmm + 0x80]
    movdqu xmm9,  [rip + _g_in_xmm + 0x90]
    movdqu xmm10, [rip + _g_in_xmm + 0xa0]
    movdqu xmm11, [rip + _g_in_xmm + 0xb0]
    movdqu xmm12, [rip + _g_in_xmm + 0xc0]
    movdqu xmm13, [rip + _g_in_xmm + 0xd0]
    movdqu xmm14, [rip + _g_in_xmm + 0xe0]
    movdqu xmm15, [rip + _g_in_xmm + 0xf0]
    lea rsp, [rip + _g_in_rflags]
    popfq
    mov rax, [rip + _g_in_gpr + 0x00]
    mov rcx, [rip + _g_in_gpr + 0x08]
    mov rdx, [rip + _g_in_gpr + 0x10]
    mov rbx, [rip + _g_in_gpr + 0x18]
    mov rbp, [rip + _g_in_gpr + 0x28]
    mov rsi, [rip + _g_in_gpr + 0x30]
    mov rdi, [rip + _g_in_gpr + 0x38]
    mov r8,  [rip + _g_in_gpr + 0x40]
    mov r9,  [rip + _g_in_gpr + 0x48]
    mov r10, [rip + _g_in_gpr + 0x50]
    mov r11, [rip + _g_in_gpr + 0x58]
    mov r12, [rip + _g_in_gpr + 0x60]
    mov r13, [rip + _g_in_gpr + 0x68]
    mov r14, [rip + _g_in_gpr + 0x70]
    mov r15, [rip + _g_in_gpr + 0x78]
    mov rsp, [rip + _g_in_gpr + 0x20]
    jmp qword ptr [rip + _g_code_entry]

.globl _armor_exit
_armor_exit:
    mov [rip + _g_out_gpr + 0x00], rax
    mov [rip + _g_out_gpr + 0x08], rcx
    mov [rip + _g_out_gpr + 0x10], rdx
    mov [rip + _g_out_gpr + 0x18], rbx
    mov [rip + _g_out_gpr + 0x20], rsp
    mov [rip + _g_out_gpr + 0x28], rbp
    mov [rip + _g_out_gpr + 0x30], rsi
    mov [rip + _g_out_gpr + 0x38], rdi
    mov [rip + _g_out_gpr + 0x40], r8
    mov [rip + _g_out_gpr + 0x48], r9
    mov [rip + _g_out_gpr + 0x50], r10
    mov [rip + _g_out_gpr + 0x58], r11
    mov [rip + _g_out_gpr + 0x60], r12
    mov [rip + _g_out_gpr + 0x68], r13
    mov [rip + _g_out_gpr + 0x70], r14
    mov [rip + _g_out_gpr + 0x78], r15
    lea rsp, [rip + _g_scratch_top]
    pushfq
    pop qword ptr [rip + _g_out_rflags]
    stmxcsr [rip + _g_out_mxcsr]
    movdqu [rip + _g_out_xmm + 0x00], xmm0
    movdqu [rip + _g_out_xmm + 0x10], xmm1
    movdqu [rip + _g_out_xmm + 0x20], xmm2
    movdqu [rip + _g_out_xmm + 0x30], xmm3
    movdqu [rip + _g_out_xmm + 0x40], xmm4
    movdqu [rip + _g_out_xmm + 0x50], xmm5
    movdqu [rip + _g_out_xmm + 0x60], xmm6
    movdqu [rip + _g_out_xmm + 0x70], xmm7
    movdqu [rip + _g_out_xmm + 0x80], xmm8
    movdqu [rip + _g_out_xmm + 0x90], xmm9
    movdqu [rip + _g_out_xmm + 0xa0], xmm10
    movdqu [rip + _g_out_xmm + 0xb0], xmm11
    movdqu [rip + _g_out_xmm + 0xc0], xmm12
    movdqu [rip + _g_out_xmm + 0xd0], xmm13
    movdqu [rip + _g_out_xmm + 0xe0], xmm14
    movdqu [rip + _g_out_xmm + 0xf0], xmm15
    xor eax, eax
    jmp restore_host

// The signal handler redirects a faulting guest here.
.globl _armor_fault_return
_armor_fault_return:
    mov eax, 1
restore_host:
    ldmxcsr [rip + _g_host_mxcsr]
    cld
    mov rsp, [rip + _g_host_rsp]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
