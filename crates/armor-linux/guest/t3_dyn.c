#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <sys/epoll.h>
#include <sys/stat.h>
#include <sys/wait.h>
static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)
int main(int argc, char **argv) {
  void *h = dlopen("libm.so.6", RTLD_NOW); CHECK(h);
  double (*cosp)(double) = h ? (double (*)(double))dlsym(h, "cos") : 0; CHECK(cosp && cosp(0.0) == 1.0);
  struct stat st; CHECK(stat("/etc", &st) == 0 && S_ISDIR(st.st_mode));
  int p[2]; CHECK(pipe(p) == 0);
  int ep = epoll_create1(0); CHECK(ep >= 0);
  struct epoll_event ev = { .events = EPOLLIN, .data.u64 = 0x1122334455667788ull };
  CHECK(epoll_ctl(ep, EPOLL_CTL_ADD, p[0], &ev) == 0);
  CHECK(write(p[1], "x", 1) == 1);
  struct epoll_event out[2]; memset(out, 0, sizeof out);
  CHECK(epoll_wait(ep, out, 2, 1000) == 1 && out[0].data.u64 == 0x1122334455667788ull && (out[0].events & EPOLLIN));
  int q[2]; CHECK(pipe(q) == 0);
  pid_t pid = fork();
  if (pid == 0) {
    dup2(q[1], 1); close(q[0]);
    char *av[] = { "echo", "child-echo", NULL };
    execv(argc > 1 ? argv[1] : "/bin/echo", av); _exit(99);
  }
  close(q[1]); char buf[64] = {0}; ssize_t n = read(q[0], buf, sizeof buf - 1);
  int ws; CHECK(waitpid(pid, &ws, 0) == pid && WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
  CHECK(n > 0 && !strcmp(buf, "child-echo\n"));
  printf("dlopen cos=%g epoll+pipe ok fork+exec got '%.*s' %s\n", cosp ? cosp(0) : -1, (int)(n > 0 ? n - 1 : 0), buf, fails ? "FAILED" : "PASS");
  return fails;
}
