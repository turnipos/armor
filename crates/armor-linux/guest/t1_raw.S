.globl _start
_start:
  mov $1, %eax; mov $1, %edi; lea msg(%rip), %rsi; mov $len, %edx; syscall
  mov $231, %eax; mov $7, %edi; syscall
.section .rodata
msg: .ascii "raw syscall ok\n"
len = . - msg
