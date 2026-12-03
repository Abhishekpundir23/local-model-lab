#define _GNU_SOURCE
#include <errno.h>
#include <net/if.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

static void fail(const char *operation) {
    perror(operation);
    puts("GUEST_PROCESS_EXIT=125");
    reboot(RB_POWER_OFF);
    _exit(125);
}

static void mount_guest(const char *type, const char *target, unsigned long flags, const char *source) {
    if (mount("none", target, type, flags, source) != 0) fail(target);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    mount_guest("proc", "/proc", 0, NULL);
    mount_guest("sysfs", "/sys", 0, NULL);
    mount_guest("devtmpfs", "/dev", 0, NULL);
    mount_guest("hostfs", "/host", MS_RDONLY, "");
    char output_dir[4096];
    FILE *out = fopen("/guest8-output", "r");
    if (!out || !fgets(output_dir, sizeof(output_dir), out)) fail("output config");
    fclose(out);
    mount_guest("hostfs", "/out", 0, output_dir);

    struct ifreq iface = {0};
    strcpy(iface.ifr_name, "lo");
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0 || ioctl(sock, SIOCGIFFLAGS, &iface)) fail("get loopback flags");
    iface.ifr_flags |= IFF_UP;
    if (ioctl(sock, SIOCSIFFLAGS, &iface)) fail("bring up loopback");
    close(sock);

    FILE *info = fopen("/proc/meminfo", "r");
    char line[256];
    if (!info) fail("read meminfo");
    puts("GUEST_MEMINFO_START");
    while (fgets(line, sizeof(line), info)) {
        if (strncmp(line, "Mem", 3) == 0 || strncmp(line, "SwapTotal:", 10) == 0) fputs(line, stdout);
    }
    fclose(info);
    puts("GUEST_MEMINFO_END");

    pid_t child = fork();
    if (child < 0) fail("fork");
    if (child == 0) {
        setenv("PATH", "/usr/bin:/bin", 1);
        setenv("LC_ALL", "C.UTF-8", 1);
        setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
        execl("/usr/bin/python3", "python3", "/guest8-exec.py", (char *)NULL);
        perror("exec python");
        _exit(127);
    }
    int status;
    struct rusage usage;
    while (wait4(child, &status, 0, &usage) < 0) {
        if (errno != EINTR) fail("wait4");
    }
    printf("GUEST_PROCESS_EXIT=%d GUEST_CHILD_RUSAGE_MAXRSS_KIB=%ld\n",
           WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status), usage.ru_maxrss);
    sync();
    reboot(RB_POWER_OFF);
    return 1;
}
