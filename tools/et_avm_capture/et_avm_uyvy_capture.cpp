// ET SA8295P 4-Way AVM Fisheye Lossless UYVY (YUV422) Offline Capture Tool
//
// Captures native uncompressed 1920x1536 UYVY (YUV 4:2:2 8-bit) directly from
// SA8295P v4l2loopback nodes (/dev/video51..54) without invoking Android
// CameraService, without 4:2:0 chroma downsampling, and without JPEG encoding.
//
// Design goals for zero impact on the vehicle infotainment system:
//   - Runs at lowest CPU scheduling priority (nice +19).
//   - Passive v4l2loopback reader; never modifies camera/ISP/HAL settings.
//   - Zero-copy MMAP ring drain between low-FPS capture ticks (<1% CPU).
//   - Built-in free-disk-space guard (default 5 GB floor) to never fill /data.
//   - Clean SIGINT/SIGTERM teardown (STREAMOFF + munmap + close + manifest flush).

#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include <string>
#include <vector>

namespace {

constexpr int kNumCams = 4;
constexpr int kNumBuffers = 5;
constexpr uint32_t kDefaultWidth = 1920;
constexpr uint32_t kDefaultHeight = 1536;

volatile sig_atomic_t g_stop = 0;

void handle_signal(int) {
    g_stop = 1;
}

uint64_t monotonic_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000ULL + static_cast<uint64_t>(ts.tv_nsec) / 1000000ULL;
}

uint64_t realtime_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000ULL + static_cast<uint64_t>(ts.tv_nsec) / 1000000ULL;
}

std::string format_session_timestamp() {
    time_t now = time(nullptr);
    struct tm tm_buf;
    localtime_r(&now, &tm_buf);
    char buf[64];
    snprintf(buf, sizeof(buf), "%04d%02d%02d_%02d%02d%02d",
             tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday,
             tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
    return std::string(buf);
}

bool mkdir_p(const std::string& path) {
    if (path.empty()) return false;
    std::string cur;
    size_t pos = 0;
    if (path[0] == '/') {
        cur = "/";
        pos = 1;
    }
    while (pos <= path.size()) {
        size_t slash = path.find('/', pos);
        std::string part = (slash == std::string::npos) ? path.substr(pos) : path.substr(pos, slash - pos);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur += '/';
            cur += part;
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                fprintf(stderr, "[ERR] mkdir(%s) failed: %s\n", cur.c_str(), strerror(errno));
                return false;
            }
        }
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return true;
}

uint64_t get_free_mb(const std::string& path) {
    struct statvfs st;
    if (statvfs(path.c_str(), &st) != 0) {
        return 0;
    }
    uint64_t avail_bytes = static_cast<uint64_t>(st.f_bavail) * static_cast<uint64_t>(st.f_frsize);
    return avail_bytes / (1024ULL * 1024ULL);
}

int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

std::string fourcc_to_str(uint32_t fmt) {
    char s[5];
    s[0] = static_cast<char>(fmt & 0xFF);
    s[1] = static_cast<char>((fmt >> 8) & 0xFF);
    s[2] = static_cast<char>((fmt >> 16) & 0xFF);
    s[3] = static_cast<char>((fmt >> 24) & 0xFF);
    s[4] = '\0';
    return std::string(s);
}

struct MmapBuffer {
    void* start = MAP_FAILED;
    size_t length = 0;
    int dmabuf_fd = -1;
};

struct CamChannel {
    int index = 0;
    std::string dev_path;
    std::string tag;
    std::string out_dir;

    int fd = -1;
    bool streaming = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t pixelformat = 0;
    uint32_t bytesperline = 0;
    uint32_t sizeimage = 0;

    std::vector<MmapBuffer> bufs;
    std::vector<uint8_t> staged_frame;
    uint64_t staged_v4l2_ts_us = 0;
    bool has_staged = false;
    uint64_t frames_seen = 0;
    uint64_t frames_saved = 0;

    bool open_and_start(uint32_t req_w, uint32_t req_h) {
        fd = open(dev_path.c_str(), O_RDWR | O_NONBLOCK);
        if (fd < 0) {
            fprintf(stderr, "[ERR] open(%s) failed: %s\n", dev_path.c_str(), strerror(errno));
            return false;
        }

        struct v4l2_capability cap;
        memset(&cap, 0, sizeof(cap));
        if (xioctl(fd, VIDIOC_QUERYCAP, &cap) < 0) {
            fprintf(stderr, "[ERR] %s VIDIOC_QUERYCAP failed: %s\n", dev_path.c_str(), strerror(errno));
            close_clean();
            return false;
        }
        fprintf(stdout, "[INFO] %s driver=%s card=%s caps=0x%08x dev_caps=0x%08x\n",
                dev_path.c_str(), cap.driver, cap.card, cap.capabilities, cap.device_caps);

        struct v4l2_format fmt;
        memset(&fmt, 0, sizeof(fmt));
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (xioctl(fd, VIDIOC_G_FMT, &fmt) == 0) {
            fprintf(stdout, "[INFO] %s G_FMT: %ux%u %s sizeimage=%u bpl=%u\n",
                    dev_path.c_str(), fmt.fmt.pix.width, fmt.fmt.pix.height,
                    fourcc_to_str(fmt.fmt.pix.pixelformat).c_str(),
                    fmt.fmt.pix.sizeimage, fmt.fmt.pix.bytesperline);
        }

        // Explicitly call VIDIOC_S_FMT so v4l2loopback initializes capture queue.
        memset(&fmt, 0, sizeof(fmt));
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        fmt.fmt.pix.width = req_w;
        fmt.fmt.pix.height = req_h;
        fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_UYVY;
        fmt.fmt.pix.field = V4L2_FIELD_NONE;
        if (xioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
            fprintf(stderr, "[WARN] %s VIDIOC_S_FMT(UYVY) failed: %s, trying G_FMT\n",
                    dev_path.c_str(), strerror(errno));
            memset(&fmt, 0, sizeof(fmt));
            fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            if (xioctl(fd, VIDIOC_G_FMT, &fmt) < 0) {
                fprintf(stderr, "[ERR] %s VIDIOC_G_FMT failed: %s\n", dev_path.c_str(), strerror(errno));
                close_clean();
                return false;
            }
        }

        width = fmt.fmt.pix.width;
        height = fmt.fmt.pix.height;
        pixelformat = fmt.fmt.pix.pixelformat;
        bytesperline = fmt.fmt.pix.bytesperline;
        sizeimage = fmt.fmt.pix.sizeimage;
        if (sizeimage == 0) {
            sizeimage = width * height * 2;
        }

        struct v4l2_requestbuffers req;
        memset(&req, 0, sizeof(req));
        req.count = kNumBuffers;
        req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        req.memory = V4L2_MEMORY_MMAP;
        if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
            fprintf(stderr, "[ERR] %s VIDIOC_REQBUFS failed: %s (count=%u)\n",
                    dev_path.c_str(), strerror(errno), req.count);
            close_clean();
            return false;
        }

        bufs.resize(req.count);
        for (uint32_t i = 0; i < req.count; ++i) {
            struct v4l2_buffer buf;
            memset(&buf, 0, sizeof(buf));
            buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buf.memory = V4L2_MEMORY_MMAP;
            buf.index = i;
            if (xioctl(fd, VIDIOC_QUERYBUF, &buf) < 0) {
                fprintf(stderr, "[ERR] %s VIDIOC_QUERYBUF(%u) failed: %s\n", dev_path.c_str(), i, strerror(errno));
                close_clean();
                return false;
            }
            bufs[i].length = buf.length;

            // Qualcomm v4l2loopback (ais_v4l2_proxy_qcc6) triggers HAB buffer allocation via VIDIOC_EXPBUF.
            struct v4l2_exportbuffer expbuf;
            memset(&expbuf, 0, sizeof(expbuf));
            expbuf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            expbuf.index = i;
            expbuf.plane = 0;
            expbuf.flags = O_RDWR;
            if (xioctl(fd, VIDIOC_EXPBUF, &expbuf) == 0 && expbuf.fd >= 0) {
                bufs[i].dmabuf_fd = expbuf.fd;
                bufs[i].start = mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, expbuf.fd, 0);
                if (bufs[i].start == MAP_FAILED) {
                    bufs[i].start = mmap(nullptr, buf.length, PROT_READ, MAP_SHARED, expbuf.fd, 0);
                }
            }

            if (bufs[i].start == MAP_FAILED) {
                bufs[i].start = mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, buf.m.offset);
                if (bufs[i].start == MAP_FAILED) {
                    bufs[i].start = mmap(nullptr, buf.length, PROT_READ, MAP_SHARED, fd, buf.m.offset);
                }
            }
            if (bufs[i].start == MAP_FAILED) {
                fprintf(stderr, "[ERR] %s mmap(%u) failed: %s (len=%u offset=0x%x dmabuf_fd=%d)\n",
                        dev_path.c_str(), i, strerror(errno), buf.length, buf.m.offset, bufs[i].dmabuf_fd);
                close_clean();
                return false;
            }
        }

        for (uint32_t i = 0; i < req.count; ++i) {
            struct v4l2_buffer buf;
            memset(&buf, 0, sizeof(buf));
            buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buf.memory = V4L2_MEMORY_MMAP;
            buf.index = i;
            if (xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
                fprintf(stderr, "[ERR] %s VIDIOC_QBUF(%u) failed: %s\n", dev_path.c_str(), i, strerror(errno));
                close_clean();
                return false;
            }
        }

        enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (xioctl(fd, VIDIOC_STREAMON, &type) < 0) {
            fprintf(stderr, "[ERR] %s VIDIOC_STREAMON failed: %s\n", dev_path.c_str(), strerror(errno));
            close_clean();
            return false;
        }
        streaming = true;

        fprintf(stdout, "[INFO] Opened %s (%s): %ux%u %s bytesperline=%u sizeimage=%u bufs=%zu\n",
                dev_path.c_str(), tag.c_str(), width, height, fourcc_to_str(pixelformat).c_str(),
                bytesperline, sizeimage, bufs.size());
        return true;
    }

    // Drain all currently queued frames. If want_copy is true, copy the newest one into staged_frame.
    bool drain(bool want_copy) {
        bool got_any = false;
        while (true) {
            struct v4l2_buffer buf;
            memset(&buf, 0, sizeof(buf));
            buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buf.memory = V4L2_MEMORY_MMAP;
            if (xioctl(fd, VIDIOC_DQBUF, &buf) < 0) {
                if (errno == EAGAIN) break;
                fprintf(stderr, "[WARN] %s VIDIOC_DQBUF error: %s\n", dev_path.c_str(), strerror(errno));
                break;
            }
            got_any = true;
            frames_seen++;

            if (want_copy && buf.index < bufs.size()) {
                size_t used = buf.bytesused > 0 ? buf.bytesused : sizeimage;
                if (used > bufs[buf.index].length) used = bufs[buf.index].length;
                staged_frame.resize(used);
                memcpy(staged_frame.data(), bufs[buf.index].start, used);
                staged_v4l2_ts_us = static_cast<uint64_t>(buf.timestamp.tv_sec) * 1000000ULL +
                                    static_cast<uint64_t>(buf.timestamp.tv_usec);
                has_staged = true;
            }

            if (xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
                fprintf(stderr, "[WARN] %s VIDIOC_QBUF error: %s\n", dev_path.c_str(), strerror(errno));
                break;
            }
        }
        return got_any;
    }

    bool write_staged(uint64_t group_idx, uint64_t ts_ms, std::string& out_rel_path) {
        if (!has_staged || staged_frame.empty()) return false;
        char fname[128];
        snprintf(fname, sizeof(fname), "%06llu_%llu.uyvy",
                 static_cast<unsigned long long>(group_idx),
                 static_cast<unsigned long long>(ts_ms));
        std::string full_path = out_dir + "/" + fname;
        FILE* fp = fopen(full_path.c_str(), "wb");
        if (!fp) {
            fprintf(stderr, "[ERR] fopen(%s) failed: %s\n", full_path.c_str(), strerror(errno));
            return false;
        }
        size_t written = fwrite(staged_frame.data(), 1, staged_frame.size(), fp);
        fclose(fp);
        if (written != staged_frame.size()) {
            fprintf(stderr, "[ERR] short write on %s (%zu/%zu)\n", full_path.c_str(), written, staged_frame.size());
            return false;
        }
        out_rel_path = tag + "/" + fname;
        frames_saved++;
        has_staged = false;
        return true;
    }

    void close_clean() {
        if (streaming && fd >= 0) {
            enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            xioctl(fd, VIDIOC_STREAMOFF, &type);
            streaming = false;
        }
        for (auto& b : bufs) {
            if (b.start != MAP_FAILED && b.length > 0) {
                munmap(b.start, b.length);
                b.start = MAP_FAILED;
                b.length = 0;
            }
            if (b.dmabuf_fd >= 0) {
                close(b.dmabuf_fd);
                b.dmabuf_fd = -1;
            }
        }
        bufs.clear();
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
    }

    ~CamChannel() {
        close_clean();
    }
};

struct Config {
    std::string out_root = "/sdcard/et_avm_uyvy_capture";
    double fps = 1.0;          // Default 1.0 FPS (low overhead for vehicle SoC)
    uint64_t max_groups = 0;   // 0 = unlimited until Ctrl+C / SIGTERM / disk guard
    uint64_t duration_sec = 0; // 0 = unlimited
    uint64_t min_free_mb = 5120; // Stop safely if free space < 5 GB
    uint32_t warmup_ms = 1000; // Discard first 1s of frames so AE/ring stabilizes
    std::vector<std::string> devs = {"/dev/video51", "/dev/video52", "/dev/video53", "/dev/video54"};
    std::vector<std::string> tags = {"rear_video51", "front_video52", "left_video53", "right_video54"};
};

void print_usage(const char* prog) {
    printf(
        "Usage: %s [options]\n"
        "  --out <dir>          Root output directory (default: /sdcard/et_avm_uyvy_capture)\n"
        "  --fps <float>        Capture frequency in Hz, e.g. 0.5, 1.0, 2.0 (default: 1.0)\n"
        "  --max-frames <N>     Stop after N synchronized 4-cam groups (default: 0 = unlimited)\n"
        "  --duration <sec>     Stop after <sec> seconds (default: 0 = unlimited)\n"
        "  --min-free-mb <MB>   Safety free-space floor in MB (default: 5120)\n"
        "  --warmup-ms <ms>     Initial warmup drain duration in ms (default: 1000)\n"
        "  --help               Show this help\n",
        prog);
}

bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            exit(0);
        } else if (arg == "--out" && i + 1 < argc) {
            cfg.out_root = argv[++i];
        } else if (arg == "--fps" && i + 1 < argc) {
            cfg.fps = atof(argv[++i]);
            if (cfg.fps <= 0.0 || cfg.fps > 15.0) {
                fprintf(stderr, "[ERR] --fps must be in (0, 15.0]\n");
                return false;
            }
        } else if (arg == "--max-frames" && i + 1 < argc) {
            cfg.max_groups = strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--duration" && i + 1 < argc) {
            cfg.duration_sec = strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--min-free-mb" && i + 1 < argc) {
            cfg.min_free_mb = strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--warmup-ms" && i + 1 < argc) {
            cfg.warmup_ms = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        } else {
            fprintf(stderr, "[ERR] Unknown or incomplete argument: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        print_usage(argv[0]);
        return 1;
    }

    // Lower scheduling priority so vehicle infotainment/AVM is never starved.
    if (setpriority(PRIO_PROCESS, 0, 19) != 0) {
        fprintf(stderr, "[WARN] setpriority(19) failed: %s\n", strerror(errno));
    }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);
    signal(SIGPIPE, SIG_IGN);

    std::string session_dir = cfg.out_root + "/session_" + format_session_timestamp();
    if (!mkdir_p(session_dir)) {
        return 2;
    }

    uint64_t free_mb = get_free_mb(session_dir);
    fprintf(stdout, "[INFO] Session dir: %s (free=%llu MB, floor=%llu MB, fps=%.2f)\n",
            session_dir.c_str(),
            static_cast<unsigned long long>(free_mb),
            static_cast<unsigned long long>(cfg.min_free_mb),
            cfg.fps);
    if (free_mb < cfg.min_free_mb) {
        fprintf(stderr, "[ERR] Not enough free disk space (%llu MB < %llu MB). Aborting.\n",
                static_cast<unsigned long long>(free_mb),
                static_cast<unsigned long long>(cfg.min_free_mb));
        return 3;
    }

    std::vector<CamChannel> cams(kNumCams);
    for (int i = 0; i < kNumCams; ++i) {
        cams[i].index = i;
        cams[i].dev_path = cfg.devs[i];
        cams[i].tag = cfg.tags[i];
        cams[i].out_dir = session_dir + "/" + cfg.tags[i];
        if (!mkdir_p(cams[i].out_dir)) {
            return 4;
        }
        if (!cams[i].open_and_start(kDefaultWidth, kDefaultHeight)) {
            fprintf(stderr, "[ERR] Failed to start %s. Aborting cleanly.\n", cams[i].dev_path.c_str());
            return 5;
        }
    }

    // Write session metadata JSON.
    {
        std::string meta_path = session_dir + "/meta.json";
        FILE* mfp = fopen(meta_path.c_str(), "w");
        if (mfp) {
            fprintf(mfp, "{\n");
            fprintf(mfp, "  \"session_dir\": \"%s\",\n", session_dir.c_str());
            fprintf(mfp, "  \"target_fps\": %.4f,\n", cfg.fps);
            fprintf(mfp, "  \"start_realtime_ms\": %llu,\n", static_cast<unsigned long long>(realtime_ms()));
            fprintf(mfp, "  \"cameras\": [\n");
            for (int i = 0; i < kNumCams; ++i) {
                fprintf(mfp,
                        "    {\"index\": %d, \"tag\": \"%s\", \"device\": \"%s\", \"width\": %u, \"height\": %u, "
                        "\"pixelformat\": \"%s\", \"bytesperline\": %u, \"sizeimage\": %u}%s\n",
                        i, cams[i].tag.c_str(), cams[i].dev_path.c_str(),
                        cams[i].width, cams[i].height,
                        fourcc_to_str(cams[i].pixelformat).c_str(),
                        cams[i].bytesperline, cams[i].sizeimage,
                        (i + 1 < kNumCams) ? "," : "");
            }
            fprintf(mfp, "  ]\n}\n");
            fclose(mfp);
        }
    }

    std::string manifest_path = session_dir + "/manifest.csv";
    FILE* csv = fopen(manifest_path.c_str(), "w");
    if (!csv) {
        fprintf(stderr, "[ERR] Failed to open %s\n", manifest_path.c_str());
        return 6;
    }
    fprintf(csv,
            "group_idx,host_realtime_ms,cam0_file,cam0_v4l2_us,cam1_file,cam1_v4l2_us,"
            "cam2_file,cam2_v4l2_us,cam3_file,cam3_v4l2_us\n");
    fflush(csv);

    const uint64_t interval_ms = static_cast<uint64_t>(1000.0 / cfg.fps + 0.5);
    const uint64_t t_start = monotonic_ms();
    const uint64_t t_warmup_end = t_start + cfg.warmup_ms;
    uint64_t next_capture_ms = t_warmup_end;
    uint64_t saved_groups = 0;
    bool armed = false;
    uint64_t armed_since_ms = 0;

    fprintf(stdout, "[INFO] Warmup %u ms, then capturing every %llu ms... (Ctrl+C or SIGTERM to stop)\n",
            cfg.warmup_ms, static_cast<unsigned long long>(interval_ms));
    fflush(stdout);

    struct pollfd pfds[kNumCams];
    for (int i = 0; i < kNumCams; ++i) {
        pfds[i].fd = cams[i].fd;
        pfds[i].events = POLLIN;
    }

    while (!g_stop) {
        uint64_t now = monotonic_ms();
        if (cfg.duration_sec > 0 && now >= t_warmup_end + cfg.duration_sec * 1000ULL) {
            fprintf(stdout, "[INFO] Reached duration limit (%llu s). Stopping.\n",
                    static_cast<unsigned long long>(cfg.duration_sec));
            break;
        }
        if (cfg.max_groups > 0 && saved_groups >= cfg.max_groups) {
            fprintf(stdout, "[INFO] Reached max-frames limit (%llu groups). Stopping.\n",
                    static_cast<unsigned long long>(cfg.max_groups));
            break;
        }

        if (!armed && now >= next_capture_ms) {
            armed = true;
            armed_since_ms = now;
            for (int i = 0; i < kNumCams; ++i) {
                cams[i].has_staged = false;
            }
        }

        int ret = poll(pfds, kNumCams, 100);
        if (ret < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "[ERR] poll() failed: %s\n", strerror(errno));
            break;
        }
        if (ret == 0) {
            continue;
        }

        for (int i = 0; i < kNumCams; ++i) {
            if (pfds[i].revents & POLLIN) {
                bool want_copy = armed && !cams[i].has_staged;
                cams[i].drain(want_copy);
            }
        }

        if (armed) {
            bool all_ready = true;
            for (int i = 0; i < kNumCams; ++i) {
                if (!cams[i].has_staged) {
                    all_ready = false;
                    break;
                }
            }
            // If one channel stalled > 500ms, still flush whatever we got and warn.
            uint64_t now2 = monotonic_ms();
            bool timed_out = (!all_ready && (now2 - armed_since_ms > 500));
            if (all_ready || timed_out) {
                uint64_t cur_free_mb = get_free_mb(session_dir);
                if (cur_free_mb < cfg.min_free_mb) {
                    fprintf(stderr, "[WARN] Free space %llu MB < floor %llu MB. Stopping safely.\n",
                            static_cast<unsigned long long>(cur_free_mb),
                            static_cast<unsigned long long>(cfg.min_free_mb));
                    break;
                }

                uint64_t ts_ms = realtime_ms();
                std::string rels[kNumCams];
                int ok_count = 0;
                for (int i = 0; i < kNumCams; ++i) {
                    if (cams[i].write_staged(saved_groups, ts_ms, rels[i])) {
                        ok_count++;
                    }
                }
                fprintf(csv, "%llu,%llu,%s,%llu,%s,%llu,%s,%llu,%s,%llu\n",
                        static_cast<unsigned long long>(saved_groups),
                        static_cast<unsigned long long>(ts_ms),
                        rels[0].c_str(), static_cast<unsigned long long>(cams[0].staged_v4l2_ts_us),
                        rels[1].c_str(), static_cast<unsigned long long>(cams[1].staged_v4l2_ts_us),
                        rels[2].c_str(), static_cast<unsigned long long>(cams[2].staged_v4l2_ts_us),
                        rels[3].c_str(), static_cast<unsigned long long>(cams[3].staged_v4l2_ts_us));
                fflush(csv);

                saved_groups++;
                if (saved_groups == 1 || saved_groups % 10 == 0 || timed_out) {
                    fprintf(stdout,
                            "[INFO] Saved group #%llu (%d/4 cams%s) | free=%llu MB | seen=[%llu,%llu,%llu,%llu]\n",
                            static_cast<unsigned long long>(saved_groups),
                            ok_count, timed_out ? ", partial-timeout" : "",
                            static_cast<unsigned long long>(cur_free_mb),
                            static_cast<unsigned long long>(cams[0].frames_seen),
                            static_cast<unsigned long long>(cams[1].frames_seen),
                            static_cast<unsigned long long>(cams[2].frames_seen),
                            static_cast<unsigned long long>(cams[3].frames_seen));
                    fflush(stdout);
                }

                armed = false;
                next_capture_ms = now2 + interval_ms;
            }
        }
    }

    fclose(csv);
    for (int i = 0; i < kNumCams; ++i) {
        cams[i].close_clean();
    }

    fprintf(stdout, "[DONE] Saved %llu synchronized 4-cam UYVY groups to %s\n",
            static_cast<unsigned long long>(saved_groups), session_dir.c_str());
    return 0;
}
