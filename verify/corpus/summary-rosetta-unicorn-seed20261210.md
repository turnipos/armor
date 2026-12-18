# difffuzz rosetta vs unicorn, seed 20261210, 10000 cases

| Metric | Value |
|---|---:|
| Agree, strict | 6877 (68.77 %) |
| Agree, minus declared limits Limits { no_mxcsr_status: true } | 9823 (98.23 %) |
| Disagree | 177 (1.77 %) |
| Instructions | 65075 |
| Wall time | 31.3 s |
| Agree, both fault divide | 48 |
| Agree, both state | 9775 |

## Disagreements by what differs

| What | Cases |
|---|---:|
| `gpr` | 150 |
| `xmm(daz)` | 7 |
| `xmm(daz,nan)` | 1 |
| `xmm(ftz)` | 12 |
| `xmm(ftz,daz)` | 6 |
| `xmm(nan)` | 1 |

## Disagreements by category (after reduction)

| Category | Cases | Example | Diff |
|---|---:|---|---|
| `gpr movsxd` | 148 | `movsxd dx,[rsi+rbx*8-9C4h]` | rdx 0x0000000000000000 vs 0x7f7b65547e190000 |
| `xmm(ftz) divpd` | 4 | `divpd xmm13,xmm2` | xmm13 0x21237643338dce6b8000000000000000 vs 0x21237643338dce6b8000000000000001 |
| `xmm(daz) maxps` | 2 | `maxps xmm0,[rsi+r10*8+9D8h]` | xmm0 0x87d12f7280000000550efef180000000 vs 0x87d12f72807fffff550efef180000000 |
| `xmm(daz) minss` | 2 | `minss xmm14,[r14+rdi*4+2FBh]` | xmm14 0x42686295853e935843e0000000000000 vs 0x42686295853e935843e000000000000f |
| `xmm(ftz,daz) cvtpd2ps` | 2 | `cvtpd2ps xmm9,xmm0` | xmm9 0x0000000000000000800000007f7fffff vs 0x0000000000000000800000017f7fffff |
| `gpr or+movsxd` | 1 | `or edi,7228872Ch; movsxd di,r15w` | rdi 0x000000000000000f vs 0x000000007228000f |
| `gpr shl+movsxd` | 1 | `shl r13d,1; movsxd r8d,r13d` | r8 0xfffffffffffffffe vs 0x00000000fffffffe |
| `xmm(daz) cvttps2dq+minpd` | 1 | `cvttps2dq xmm10,[r9+2B0h]; minpd xmm6,xmm10` | xmm6 0xc9597529c95e0aac0000000000000000 vs 0xc9597529c95e0aac00000000000011ae |
| `xmm(daz) maxpd` | 1 | `maxpd xmm1,xmm14` | xmm1 0x800000000000000048a4e504495d9576 vs 0x800000000080000048a4e504495d9576 |
| `xmm(daz) maxss` | 1 | `maxss xmm9,xmm5` | xmm9 0x7fc0000047b93670807fffff80000000 vs 0x7fc0000047b93670807fffff807fffff |
| `xmm(daz,nan) subps` | 1 | `subps xmm10,xmm2` | xmm10 0xffc00000c92348f07fe00000ff800000 vs 0x7fc00000c92348f0ffc00000ff800000 |
| `xmm(ftz) addps` | 1 | `addps xmm10,xmm3` | xmm10 0x48f530513f80000080000000ffffffff vs 0x48f530513f800000800fffffffffffff |
| `xmm(ftz) cvtpd2ps` | 1 | `cvtpd2ps xmm13,xmm9` | xmm13 0x00000000000000007f80000000000000 vs 0x00000000000000007f80000000000001 |
| `xmm(ftz) divps` | 1 | `divps xmm2,xmm15` | xmm2 0x827ca8d95cb76db77f80000000000000 vs 0x827ca8d95cb76db77f80000000000002 |
| `xmm(ftz) mulpd` | 1 | `mulpd xmm13,[r12+r10*8-0B0h]` | xmm13 0xa5a414d9883323e40000000000000000 vs 0xa5a414d9883323e40000000000000001 |
| `xmm(ftz) mulps` | 1 | `mulps xmm13,xmm11` | xmm13 0x00000000800000008359647ebf9bfa68 vs 0x0000001c800000008359647ebf9bfa68 |
| `xmm(ftz) mulss` | 1 | `mulss xmm3,[r9-75Ch]` | xmm3 0x4f4f2e8816f000f98042981100000000 vs 0x4f4f2e8816f000f9804298110000015d |
| `xmm(ftz) pmulhuw+cvtpd2ps` | 1 | `pmulhuw xmm11,xmm9; cvtpd2ps xmm9,xmm11` | xmm9 0x00000000000000000000000000000000 vs 0x00000000000000000000000100000001 |
| `xmm(ftz) punpcklwd+cvtpd2ps` | 1 | `punpcklwd xmm12,xmm6; cvtpd2ps xmm10,xmm12` | xmm10 0x00000000000000007fc45fe800000000 vs 0x00000000000000007fc45fe800000001 |
| `xmm(ftz,daz) divpd` | 1 | `divpd xmm5,xmm2` | xmm5 0x7ffc0000000000000000000000000000 vs 0x7ffc000000000000000000000266e797 |
| `xmm(ftz,daz) divps` | 1 | `divps xmm3,xmm15` | xmm3 0x80000000651651515247b5564c2f039b vs 0x80000958651651515247b5564c2f039b |
| `xmm(ftz,daz) divsd` | 1 | `divsd xmm13,[rbp+rsi*2+0ACCh]` | xmm13 0x60238f23de9a57f80000000000000000 vs 0x60238f23de9a57f80000000000000001 |
| `xmm(ftz,daz) mulsd` | 1 | `mulsd xmm9,xmm6` | xmm9 0xb0767cc5d9c7cf410000000000000000 vs 0xb0767cc5d9c7cf410000000000000001 |
| `xmm(nan) mulps` | 1 | `mulps xmm13,xmm0` | xmm13 0xd8ca395151d5d13ed36f81e07fe00000 vs 0xd8ca395151d5d13ed36f81e0ffc00000 |
