// fip-poselog: log the headset's pose from SteamVR at a fixed rate, for frame-iphone.
//
// One JSON line per sample, ft-handpanel's poses.jsonl format so either log can be used:
//   {"t": <CLOCK_MONOTONIC ns>, "hmd": {"m": [12 floats, 3x4 row-major], "r": <ETrackingResult>, "ok": <bool>}}
// The pose is TrackingUniverseStanding, sampled with no prediction (0 s). Camera frames are
// matched to it by time (fip/source.py, PoseHistory).
//
// usage: fip-poselog OUT.jsonl [--hz 250] [--seconds S]
// Stops on SIGINT/SIGTERM, after --seconds, or when SteamVR quits.
#include <openvr.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int) { g_stop = 1; }

static long long mono_ns()
{
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s OUT.jsonl [--hz N] [--seconds S]\n", argv[0]);
        return 2;
    }
    const char *out = argv[1];
    double hz = 250, seconds = 0;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--hz"))
            hz = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--seconds"))
            seconds = atof(argv[i + 1]);
    }
    if (hz <= 0 || hz > 1000) {
        fprintf(stderr, "--hz must be in (0, 1000]\n");
        return 2;
    }

    vr::EVRInitError err = vr::VRInitError_None;
    vr::IVRSystem *sys = vr::VR_Init(&err, vr::VRApplication_Background);
    if (!sys) {
        fprintf(stderr, "VR_Init: %s\n", vr::VR_GetVRInitErrorAsEnglishDescription(err));
        return 1;
    }

    FILE *f = fopen(out, "a");
    if (!f) {
        perror(out);
        vr::VR_Shutdown();
        return 1;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    const long long period = (long long)(1e9 / hz);
    const long long start = mono_ns();
    long long next = start;
    long long n = 0, valid = 0;

    while (!g_stop) {
        vr::VREvent_t ev;
        while (sys->PollNextEvent(&ev, sizeof(ev)))
            if (ev.eventType == vr::VREvent_Quit)
                g_stop = 1;

        vr::TrackedDevicePose_t pose;
        const long long t = mono_ns();
        sys->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseStanding, 0, &pose, 1);
        const vr::HmdMatrix34_t &m = pose.mDeviceToAbsoluteTracking;
        fprintf(f, "{\"t\": %lld, \"hmd\": {\"m\": [", t);
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 4; c++)
                fprintf(f, "%s%.7g", (r || c) ? ", " : "", m.m[r][c]);
        fprintf(f, "], \"r\": %d, \"ok\": %s}}\n", (int)pose.eTrackingResult,
                pose.bPoseIsValid ? "true" : "false");
        n++;
        valid += pose.bPoseIsValid;
        if ((n & 255) == 0)
            fflush(f);

        if (seconds > 0 && (t - start) >= (long long)(seconds * 1e9))
            break;
        next += period;
        long long now = mono_ns();
        if (next < now)
            next = now;                    // fell behind: don't burst to catch up
        timespec ts = { (time_t)((next - now) / 1000000000LL), (long)((next - now) % 1000000000LL) };
        nanosleep(&ts, nullptr);
    }

    fclose(f);
    vr::VR_Shutdown();
    fprintf(stderr, "fip-poselog: %lld samples (%lld valid) in %.1f s\n", n, valid, (mono_ns() - start) / 1e9);
    return 0;
}
