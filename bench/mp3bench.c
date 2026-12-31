/* mp3bench file.mp3 [reps] [decoder] [dump.f32]
 * Demuxes the file into memory, then times decoding alone on one thread.
 * Prints: <best ms> ms  <x> x  seconds=<s>  hash=<FNV-1a of the decoded samples>
 * dump.f32 receives the samples of mp3float, interleaved. */
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/mem.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    AVFormatContext *fmt = NULL;
    AVPacket **pkt = NULL;
    uint64_t hash = 1469598103934665603ULL;
    double best = 1e30, seconds = 0;
    int reps, n = 0, stream;
    FILE *dump = NULL;

    if (argc < 2)
        return 2;
    reps = argc > 2 ? atoi(argv[2]) : 5;
    if (reps < 1)
        reps = 1;
    av_log_set_level(AV_LOG_QUIET);
    if (avformat_open_input(&fmt, argv[1], NULL, NULL) < 0 ||
        avformat_find_stream_info(fmt, NULL) < 0) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    stream = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, NULL, 0);
    if (stream < 0 || fmt->streams[stream]->codecpar->codec_id != AV_CODEC_ID_MP3) {
        fprintf(stderr, "not an MP3 file\n");
        return 1;
    }
    for (;;) {
        AVPacket *p = av_packet_alloc();
        if (!p || av_read_frame(fmt, p) < 0) {
            av_packet_free(&p);
            break;
        }
        if (p->stream_index != stream) {
            av_packet_free(&p);
            continue;
        }
        pkt = av_realloc_f(pkt, n + 1, sizeof(*pkt));
        if (!pkt)
            return 1;
        pkt[n++] = p;
    }

    const AVCodec *codec = avcodec_find_decoder_by_name(argc > 3 ? argv[3] : "mp3float");
    if (!codec)
        return 1;

    if (argc > 4 && !(dump = fopen(argv[4], "wb")))
        return 1;

    /* pass 0 hashes the output and is not timed */
    for (int r = 0; r <= reps; r++) {
        AVCodecContext *ctx = avcodec_alloc_context3(codec);
        AVFrame *frame = av_frame_alloc();
        int64_t samples = 0;
        int rate = 0;

        avcodec_parameters_to_context(ctx, fmt->streams[stream]->codecpar);
        ctx->thread_count = 1;
        if (avcodec_open2(ctx, codec, NULL) < 0)
            return 1;
        double t = now();
        for (int i = 0; i < n; i++) {
            if (avcodec_send_packet(ctx, pkt[i]) < 0)
                continue;
            while (avcodec_receive_frame(ctx, frame) >= 0) {
                samples += frame->nb_samples;
                rate = frame->sample_rate;
                if (r)
                    continue;
                size_t bytes = (size_t)frame->nb_samples *
                               av_get_bytes_per_sample(frame->format);
                for (int ch = 0; ch < frame->ch_layout.nb_channels; ch++)
                    for (size_t k = 0; k < bytes; k++)
                        hash = (hash ^ frame->extended_data[ch][k]) * 1099511628211ULL;
                if (dump && frame->format == AV_SAMPLE_FMT_FLTP)
                    for (int i = 0; i < frame->nb_samples; i++)
                        for (int ch = 0; ch < frame->ch_layout.nb_channels; ch++)
                            if (fwrite((float *)frame->extended_data[ch] + i, 4, 1, dump) != 1)
                                return 1;
            }
        }
        t = now() - t;
        if (r && t < best)
            best = t;
        if (dump && fclose(dump))
            return 1;
        dump = NULL;
        if (!rate)
            return 1;
        seconds = (double)samples / rate;
        av_frame_free(&frame);
        avcodec_free_context(&ctx);
    }
    printf("%.2f ms  %.0f x  seconds=%.1f  hash=%016llx\n", best * 1e3,
           seconds / best, seconds, (unsigned long long)hash);
    return 0;
}
