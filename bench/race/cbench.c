/* cbench minimp3|dr_mp3|mpg123|mpg123-mono-half file.mp3 reps : best time of one C decoder on a file held in
 * memory. A 4th argument writes the samples to the standard output instead. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <mpg123.h>
#define MINIMP3_IMPLEMENTATION
#define MINIMP3_FLOAT_OUTPUT
#include "minimp3.h"
#define DR_MP3_IMPLEMENTATION
#define DR_MP3_FLOAT_OUTPUT
#include "dr_mp3.h"
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static FILE *dump; static size_t total;
static inline void sink(const float*p,size_t n){total+=n;__asm__ volatile(""::"r"(p):"memory");if(dump)fwrite(p,4,n,dump);}
static void r_minimp3(const uint8_t*d,size_t n){static mp3dec_t m;mp3dec_init(&m);mp3dec_frame_info_t i;float pcm[MINIMP3_MAX_SAMPLES_PER_FRAME];
 while(n){int s=mp3dec_decode_frame(&m,d,n>1<<30?1<<30:n,pcm,&i);if(!i.frame_bytes)break;d+=i.frame_bytes;n-=i.frame_bytes;if(s)sink(pcm,s*i.channels);}}
static void r_dr(const uint8_t*d,size_t n){static drmp3dec m;drmp3dec_init(&m);drmp3dec_frame_info i;float pcm[DRMP3_MAX_SAMPLES_PER_FRAME];
 while(n){int s=drmp3dec_decode_frame(&m,d,n,pcm,&i);if(!i.frame_bytes)break;d+=i.frame_bytes;n-=i.frame_bytes;if(s)sink(pcm,s*i.channels);}}
static const char*mdec;static int half;
static void r_mpg(const uint8_t*d,size_t n){int e;mpg123_handle*h=mpg123_new(mdec,&e);mpg123_param(h,MPG123_FLAGS,MPG123_FORCE_FLOAT|MPG123_QUIET|(half?MPG123_MONO_MIX:0),0);if(half)mpg123_param(h,MPG123_DOWN_SAMPLE,1,0);mpg123_param(h,MPG123_REMOVE_FLAGS,MPG123_GAPLESS,0);
 mpg123_open_feed(h);size_t at=0;for(;;){unsigned char*a;size_t b;off_t num;int r=mpg123_decode_frame(h,&num,&a,&b);
 if(r==MPG123_NEED_MORE){if(at>=n)break;size_t k=n-at<16384?n-at:16384;mpg123_feed(h,d+at,k);at+=k;}
 else if(r==MPG123_OK){if(b)sink((float*)a,b/4);}else if(r!=MPG123_NEW_FORMAT)break;}
 if(dump)fprintf(stderr,"%s\n",mpg123_current_decoder(h));mpg123_delete(h);}
int main(int c,char**a){FILE*f=fopen(a[2],"rb");fseek(f,0,2);size_t n=ftell(f);rewind(f);uint8_t*d=calloc(1,n+4096);fread(d,1,n,f);mpg123_init();
 void(*r)(const uint8_t*,size_t)=!strcmp(a[1],"minimp3")?r_minimp3:!strcmp(a[1],"dr_mp3")?r_dr:r_mpg;
 half=!strcmp(a[1],"mpg123-mono-half");
 if(c>4){dump=stdout;r(d,n);return 0;}
 double b=1e9;int k=atoi(a[3]);for(int i=0;i<k;i++){total=0;double t=now();r(d,n);t=now()-t;if(t<b)b=t;}printf("%.2f ms samples %zu\n",b*1e3,total);}
