#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include "kernels_f32.h"

// Qwen3.5 VisionPatchEmbed：同一合并块的四个 patch 连续，通道在 patch 内优先。
static float cubic(float d) {
    d = fabsf(d);
    if (d <= 1) return ((1.5f*d - 2.5f)*d)*d + 1;
    if (d < 2) return ((-0.5f*d + 2.5f)*d - 4)*d + 2;
    return 0;
}
static int clamp(int x, int n) { return x < 0 ? 0 : x >= n ? n-1 : x; }
void ht_vision_patches(float *out, const uint8_t *pixels, int w, int h, int stride,
                       int channels, int nx, int ny, const float *mean, const float *sd) {
    int width = nx*16, height = ny*16;
    for (int y=0; y<height; ++y) for (int x=0; x<width; ++x) {
        float sy=(y+0.5f)*h/height-0.5f, sx=(x+0.5f)*w/width-0.5f;
        int iy=(int)floorf(sy), ix=(int)floorf(sx);
        float rgb[3]={0};
        for(int dy=-1; dy<=2; ++dy) for(int dx=-1; dx<=2; ++dx) {
            const uint8_t *p=pixels+clamp(iy+dy,h)*stride+clamp(ix+dx,w)*channels;
            float weight=cubic(sx-ix-dx)*cubic(sy-iy-dy);
            for(int c=0;c<3;++c) rgb[c]+=p[c]*weight;
        }
        int patch=((y/32)*(nx/2)+x/32)*4+(y/16%2)*2+x/16%2;
        for(int c=0;c<3;++c) out[patch*768+c*256+y%16*16+x%16]=
            (roundf(fminf(255,fmaxf(0,rgb[c])))/255-mean[c])/sd[c];
    }
}

// 学习位置表按网格两端对齐做双线性插值，输出仍按合并块排列。
void ht_vision_position(float *x,const float *table,int side,int nx,int ny,int d) {
    for(int i=0;i<nx*ny;++i) {
        float y=((i/4/(nx/2))*2+i%4/2)*(side-1.0f)/(ny-1);
        float col=((i/4%(nx/2))*2+i%2)*(side-1.0f)/(nx-1);
        int a=(int)y,b=(int)col;
        for(int j=0;j<d;++j) {
            float v=0;
            for(int dy=0;dy<2;++dy) for(int dx=0;dx<2;++dx)
                v+=table[(clamp(a+dy,side)*side+clamp(b+dx,side))*d+j]*
                    (dy?y-a:1-(y-a))*(dx?col-b:1-(col-b));
            x[i*d+j]+=v;
        }
    }
}
void ht_vision_norm(float *out,const float *x,const float *weight,const float *bias,
                    int rows,int d,float eps) {
    for(int i=0;i<rows;++i) {
        double mean=0,var=0;
        for(int j=0;j<d;++j) mean+=x[i*d+j];
        mean/=d;
        for(int j=0;j<d;++j) {double v=x[i*d+j]-mean;var+=v*v;}
        float inv=1/sqrtf((float)(var/d)+eps);
        for(int j=0;j<d;++j) out[i*d+j]=(x[i*d+j]-(float)mean)*inv*weight[j]+bias[j];
    }
}
void ht_vision_bias(float *out,const float *bias,const float *res,int rows,int d,int gelu) {
    for(int i=0;i<rows;++i) for(int j=0;j<d;++j) {
        int k=i*d+j;
        float x=out[k]+bias[j];
        if(gelu) x=0.5f*x*(1+tanhf(0.7978845608f*(x+0.044715f*x*x*x)));
        out[k]=res ? x+res[k] : x;
    }
}
// Qwen3.5 VisionRotaryEmbedding：前半段频率用于高度，后半段用于宽度，Q/K 共用。
void ht_vision_attention(float *out,float *qkv,float *score,int nx,int ny,int d,int heads) {
    int n=nx*ny, hd=d/heads, half=hd/2;
    for(int i=0;i<n;++i) for(int j=0;j<half;++j) {
        int y=i/4/(nx/2)*2+i%4/2, x=i/4%(nx/2)*2+i%2;
        float angle=(j<half/2?y:x)*powf(10000,-(float)(j%(half/2))/(half/2));
        float c=cosf(angle),s=sinf(angle);
        for(int a=0;a<2*heads;++a) {
            float *p=qkv+i*3*d+a*hd+j, u=p[0],v=p[half];
            p[0]=u*c-v*s; p[half]=u*s+v*c;
        }
    }
    float scale=1/sqrtf(hd);
    for(int i=0;i<n;++i) for(int a=0;a<heads;++a) {
        const float *q=qkv+i*3*d+a*hd;
        float max=-INFINITY,sum=0;
        for(int k=0;k<n;++k) {
            score[k]=scale*f32_dot_f32(hd,q,qkv+k*3*d+d+a*hd);
            max=fmaxf(max,score[k]);
        }
        for(int k=0;k<n;++k) {score[k]=expf(score[k]-max);sum+=score[k];}
        float *dst=out+i*d+a*hd;
        for(int j=0;j<hd;++j) dst[j]=0;
        for(int k=0;k<n;++k) {
            const float *v=qkv+k*3*d+2*d+a*hd;
            float p=score[k]/sum;
            for(int j=0;j<hd;++j) dst[j]+=p*v[j];
        }
    }
}
