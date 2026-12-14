/* Headless EGL + OpenGL ES 3.0 Side-by-Side stereo renderer over GBM DMA-BUF.
 *
 * Renders the normalized iPhone 17 Pro Max 3D model directly into triple-buffered
 * linear ABGR8888 GBM buffers (zero-copy DMA-BUF via EGL_LINUX_DMA_BUF_EXT +
 * glEGLImageTargetRenderbufferStorageOES) for SteamVR VROverlayFlags_SideBySide_Parallel.
 */
#define _GNU_SOURCE
#define EGL_EGLEXT_PROTOTYPES
#define GL_GLEXT_PROTOTYPES

#include "fip3d.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <gbm.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>

#ifndef DRM_FORMAT_ABGR8888
#define DRM_FORMAT_ABGR8888 0x34324241u
#endif

#ifndef EGL_PLATFORM_GBM_KHR
#define EGL_PLATFORM_GBM_KHR 0x31D7
#endif

#define FIP3D_MAX_PARTS 64

static char g_last_err[512] = "";

static void set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_err, sizeof(g_last_err), fmt, ap);
    va_end(ap);
}

const char *fip3d_last_error(void) {
    return g_last_err;
}

typedef struct {
    struct gbm_bo *bo;
    int dmabuf_fd;
    uint32_t stride;
    uint32_t offset;
    EGLImageKHR egl_img;
    GLuint color_rb;
    GLuint depth_rb;
    GLuint fbo;
} fip3d_slot;

typedef struct {
    GLuint vao;
    GLuint vbo;
    GLuint ibo;
    GLsizei num_indices;
    float base_color[4];
    float metallic;
    float roughness;
    int is_screen;
    int is_blend;
    GLuint static_tex;
} fip3d_part;

struct fip3d_ctx {
    int drm_fd;
    struct gbm_device *gbm;
    EGLDisplay dpy;
    EGLContext egl_ctx;

    int eye_w;
    int eye_h;
    int total_w;
    int total_h;

    fip3d_slot slots[FIP3D_NUM_SLOTS];
    int next_slot;

    GLuint body_prog;
    GLuint screen_prog;

    /* Body shader uniforms */
    GLint u_body_model;
    GLint u_body_view;
    GLint u_body_proj;
    GLint u_body_eye;
    GLint u_body_color;
    GLint u_body_metallic;
    GLint u_body_roughness;
    GLint u_body_has_tex;
    GLint u_body_tex;

    /* Screen shader uniforms */
    GLint u_scr_model;
    GLint u_scr_view;
    GLint u_scr_proj;
    GLint u_scr_eye;
    GLint u_scr_rot;
    GLint u_scr_tex;
    GLint u_scr_has_tex;

    GLuint screen_tex;
    int screen_tex_w;
    int screen_tex_h;

    fip3d_part parts[FIP3D_MAX_PARTS];
    int num_parts;

    PFNEGLCREATEIMAGEKHRPROC p_eglCreateImageKHR;
    PFNEGLDESTROYIMAGEKHRPROC p_eglDestroyImageKHR;
    PFNGLEGLIMAGETARGETRENDERBUFFERSTORAGEOESPROC p_glEGLImageTargetRenderbufferStorageOES;
};

static const char *VS_COMMON =
    "#version 300 es\n"
    "precision highp float;\n"
    "layout(location = 0) in vec3 a_pos;\n"
    "layout(location = 1) in vec3 a_norm;\n"
    "layout(location = 2) in vec2 a_uv;\n"
    "uniform mat4 u_model;\n"
    "uniform mat4 u_view;\n"
    "uniform mat4 u_proj;\n"
    "out vec3 v_world_pos;\n"
    "out vec3 v_world_norm;\n"
    "out vec2 v_uv;\n"
    "void main() {\n"
    "    vec4 wp = u_model * vec4(a_pos, 1.0);\n"
    "    v_world_pos = wp.xyz;\n"
    "    v_world_norm = normalize(mat3(u_model) * a_norm);\n"
    "    v_uv = a_uv;\n"
    "    gl_Position = u_proj * u_view * wp;\n"
    "}\n";

/* PBR-like Blinn-Phong shader for metallic titanium body, camera rings, and glass */
static const char *FS_BODY =
    "#version 300 es\n"
    "precision highp float;\n"
    "in vec3 v_world_pos;\n"
    "in vec3 v_world_norm;\n"
    "in vec2 v_uv;\n"
    "uniform vec3 u_eye;\n"
    "uniform vec4 u_color;\n"
    "uniform float u_metallic;\n"
    "uniform float u_roughness;\n"
    "uniform int u_has_tex;\n"
    "uniform sampler2D u_tex;\n"
    "out vec4 frag_color;\n"
    "void main() {\n"
    "    vec3 V = normalize(u_eye - v_world_pos);\n"
    "    vec3 N = normalize(v_world_norm);\n"
    "    if (dot(N, V) < 0.0) N = -N;\n"
    "    vec4 base = u_color;\n"
    "    if (u_has_tex != 0) {\n"
    "        vec4 t = texture(u_tex, v_uv);\n"
    "        base.rgb *= t.rgb;\n"
    "        base.a *= t.a;\n"
    "    }\n"
    "    /* Studio 3-point lights anchored relative to view & world up */\n"
    "    vec3 up_ref = abs(V.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);\n"
    "    vec3 R_cam = normalize(cross(up_ref, V));\n"
    "    vec3 U_cam = cross(V, R_cam);\n"
    "    vec3 L_key  = normalize(0.45 * R_cam + 0.55 * U_cam + 0.70 * V);\n"
    "    vec3 L_fill = normalize(-0.65 * R_cam + 0.20 * U_cam + 0.73 * V);\n"
    "    vec3 L_rim  = normalize(0.10 * R_cam + 0.85 * U_cam - 0.52 * V);\n"
    "    float nd_k = max(dot(N, L_key), 0.0);\n"
    "    float nd_f = max(dot(N, L_fill), 0.0);\n"
    "    float nd_r = max(dot(N, L_rim), 0.0);\n"
    "    float rough = clamp(u_roughness, 0.06, 1.0);\n"
    "    float shininess = mix(180.0, 10.0, rough * rough);\n"
    "    vec3 H_k = normalize(L_key + V);\n"
    "    vec3 H_f = normalize(L_fill + V);\n"
    "    float spec_k = pow(max(dot(N, H_k), 0.0), shininess);\n"
    "    float spec_f = pow(max(dot(N, H_f), 0.0), shininess * 0.5);\n"
    "    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 4.0);\n"
    "    vec3 F0 = mix(vec3(0.06), base.rgb, u_metallic);\n"
    "    vec3 spec_col = mix(F0, vec3(1.0), fresnel * 0.65);\n"
    "    float diff_weight = 1.0 - 0.55 * u_metallic;\n"
    "    vec3 ambient = base.rgb * (0.20 + 0.08 * fresnel);\n"
    "    vec3 diffuse = base.rgb * diff_weight * (0.82 * nd_k + 0.34 * nd_f + 0.18 * nd_r);\n"
    "    float spec_strength = mix(1.05, 0.22, rough);\n"
    "    vec3 specular = spec_col * spec_strength * (0.80 * spec_k + 0.25 * spec_f);\n"
    "    vec3 col = ambient + diffuse + specular;\n"
    "    frag_color = vec4(clamp(col, 0.0, 1.0), base.a);\n"
    "}\n";

/* Crisp emissive OLED shader for screen.001 with portrait/landscape UV rotation */
static const char *FS_SCREEN =
    "#version 300 es\n"
    "precision highp float;\n"
    "in vec3 v_world_pos;\n"
    "in vec3 v_world_norm;\n"
    "in vec2 v_uv;\n"
    "uniform vec3 u_eye;\n"
    "uniform int u_rot;\n"
    "uniform int u_has_tex;\n"
    "uniform sampler2D u_tex;\n"
    "out vec4 frag_color;\n"
    "void main() {\n"
    "    /* Mesh UV: u=0 left (+y), u=1 right (-y), v=1 top (+x), v=0 bottom (-x).\n"
    "     * OpenGL texture row 0 (top of AirPlay frame) is at tex_y = 0. */\n"
    "    vec2 uv;\n"
    "    if (u_rot == 0) {\n"
    "        uv = vec2(v_uv.x, 1.0 - v_uv.y);\n"
    "    } else if (u_rot == 1) {\n"
    "        /* Landscape with +y up: image top at +y (u=0), image right at +x (v=1) */\n"
    "        uv = vec2(v_uv.y, v_uv.x);\n"
    "    } else if (u_rot == 2) {\n"
    "        /* Landscape with -y up: image top at -y (u=1), image right at -x (v=0) */\n"
    "        uv = vec2(1.0 - v_uv.y, 1.0 - v_uv.x);\n"
    "    } else {\n"
    "        /* Upside down */\n"
    "        uv = vec2(1.0 - v_uv.x, v_uv.y);\n"
    "    }\n"
    "    vec3 col;\n"
    "    if (u_has_tex != 0) {\n"
    "        col = texture(u_tex, clamp(uv, 0.0, 1.0)).rgb;\n"
    "    } else {\n"
    "        col = vec3(0.05, 0.07, 0.12);\n"
    "    }\n"
    "    frag_color = vec4(col, 1.0);\n"
    "}\n";

static GLuint compile_shader(GLenum type, const char *src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[384];
        glGetShaderInfoLog(sh, sizeof(log), NULL, log);
        set_err("shader compile failed: %s", log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static GLuint link_program(const char *vs_src, const char *fs_src) {
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    if (!vs) return 0;
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!fs) {
        glDeleteShader(vs);
        return 0;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[384];
        glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        set_err("program link failed: %s", log);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

static int init_slot(fip3d_ctx *ctx, fip3d_slot *s) {
    memset(s, 0, sizeof(*s));
    s->dmabuf_fd = -1;

    s->bo = gbm_bo_create(
        ctx->gbm,
        (uint32_t)ctx->total_w,
        (uint32_t)ctx->total_h,
        GBM_FORMAT_ABGR8888,
        GBM_BO_USE_RENDERING | GBM_BO_USE_LINEAR);
    if (!s->bo) {
        set_err("gbm_bo_create(%dx%d) failed", ctx->total_w, ctx->total_h);
        return -1;
    }

    s->dmabuf_fd = gbm_bo_get_fd(s->bo);
    if (s->dmabuf_fd < 0) {
        set_err("gbm_bo_get_fd failed");
        return -1;
    }
    s->stride = gbm_bo_get_stride(s->bo);
    s->offset = gbm_bo_get_offset(s->bo, 0);

    EGLint attribs[] = {
        EGL_WIDTH, ctx->total_w,
        EGL_HEIGHT, ctx->total_h,
        EGL_LINUX_DRM_FOURCC_EXT, (EGLint)DRM_FORMAT_ABGR8888,
        EGL_DMA_BUF_PLANE0_FD_EXT, s->dmabuf_fd,
        EGL_DMA_BUF_PLANE0_OFFSET_EXT, (EGLint)s->offset,
        EGL_DMA_BUF_PLANE0_PITCH_EXT, (EGLint)s->stride,
        EGL_NONE
    };
    s->egl_img = ctx->p_eglCreateImageKHR(
        ctx->dpy, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, NULL, attribs);
    if (s->egl_img == EGL_NO_IMAGE_KHR) {
        set_err("eglCreateImageKHR(DMA_BUF) failed: 0x%x", eglGetError());
        return -1;
    }

    glGenRenderbuffers(1, &s->color_rb);
    glBindRenderbuffer(GL_RENDERBUFFER, s->color_rb);
    ctx->p_glEGLImageTargetRenderbufferStorageOES(GL_RENDERBUFFER, s->egl_img);
    GLenum gl_err = glGetError();
    if (gl_err != GL_NO_ERROR) {
        set_err("glEGLImageTargetRenderbufferStorageOES failed: 0x%x", gl_err);
        return -1;
    }

    glGenRenderbuffers(1, &s->depth_rb);
    glBindRenderbuffer(GL_RENDERBUFFER, s->depth_rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, ctx->total_w, ctx->total_h);

    glGenFramebuffers(1, &s->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, s->color_rb);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, s->depth_rb);

    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        set_err("FBO incomplete: 0x%x", status);
        return -1;
    }
    return 0;
}

fip3d_ctx *fip3d_create(int eye_w, int eye_h, const char *render_node) {
    if (eye_w <= 0 || eye_h <= 0) {
        set_err("invalid eye dimensions %dx%d", eye_w, eye_h);
        return NULL;
    }
    if (!render_node || !render_node[0]) {
        render_node = "/dev/dri/renderD128";
    }

    fip3d_ctx *ctx = (fip3d_ctx *)calloc(1, sizeof(fip3d_ctx));
    if (!ctx) {
        set_err("out of memory");
        return NULL;
    }
    ctx->drm_fd = -1;
    ctx->dpy = EGL_NO_DISPLAY;
    ctx->egl_ctx = EGL_NO_CONTEXT;
    ctx->eye_w = eye_w;
    ctx->eye_h = eye_h;
    ctx->total_w = eye_w * 2;
    ctx->total_h = eye_h;
    for (int i = 0; i < FIP3D_NUM_SLOTS; ++i) {
        ctx->slots[i].dmabuf_fd = -1;
        ctx->slots[i].egl_img = EGL_NO_IMAGE_KHR;
    }

    ctx->drm_fd = open(render_node, O_RDWR | O_CLOEXEC);
    if (ctx->drm_fd < 0) {
        set_err("open(%s) failed: %s", render_node, strerror(errno));
        fip3d_destroy(ctx);
        return NULL;
    }

    ctx->gbm = gbm_create_device(ctx->drm_fd);
    if (!ctx->gbm) {
        set_err("gbm_create_device failed");
        fip3d_destroy(ctx);
        return NULL;
    }

    PFNEGLGETPLATFORMDISPLAYEXTPROC p_get_plat_dpy =
        (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
    if (p_get_plat_dpy) {
        ctx->dpy = p_get_plat_dpy(EGL_PLATFORM_GBM_KHR, ctx->gbm, NULL);
    } else {
        ctx->dpy = eglGetDisplay((EGLNativeDisplayType)ctx->gbm);
    }
    if (ctx->dpy == EGL_NO_DISPLAY) {
        set_err("eglGetPlatformDisplay(GBM) failed: 0x%x", eglGetError());
        fip3d_destroy(ctx);
        return NULL;
    }

    EGLint major = 0, minor = 0;
    if (!eglInitialize(ctx->dpy, &major, &minor)) {
        set_err("eglInitialize failed: 0x%x", eglGetError());
        fip3d_destroy(ctx);
        return NULL;
    }

    if (!eglBindAPI(EGL_OPENGL_ES_API)) {
        set_err("eglBindAPI(GLES) failed: 0x%x", eglGetError());
        fip3d_destroy(ctx);
        return NULL;
    }

    EGLConfig cfg = NULL;
    EGLint num_cfg = 0;
    const EGLint cfg_attribs[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8,
        EGL_GREEN_SIZE, 8,
        EGL_BLUE_SIZE, 8,
        EGL_ALPHA_SIZE, 8,
        EGL_NONE
    };
    if (!eglChooseConfig(ctx->dpy, cfg_attribs, &cfg, 1, &num_cfg) || num_cfg < 1) {
        cfg = EGL_NO_CONFIG_KHR;
    }

    const EGLint ctx_attribs[] = {
        EGL_CONTEXT_CLIENT_VERSION, 3,
        EGL_NONE
    };
    ctx->egl_ctx = eglCreateContext(ctx->dpy, cfg, EGL_NO_CONTEXT, ctx_attribs);
    if (ctx->egl_ctx == EGL_NO_CONTEXT) {
        set_err("eglCreateContext(GLES3) failed: 0x%x", eglGetError());
        fip3d_destroy(ctx);
        return NULL;
    }

    if (!eglMakeCurrent(ctx->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx->egl_ctx)) {
        set_err("eglMakeCurrent(surfaceless) failed: 0x%x", eglGetError());
        fip3d_destroy(ctx);
        return NULL;
    }

    ctx->p_eglCreateImageKHR =
        (PFNEGLCREATEIMAGEKHRPROC)eglGetProcAddress("eglCreateImageKHR");
    ctx->p_eglDestroyImageKHR =
        (PFNEGLDESTROYIMAGEKHRPROC)eglGetProcAddress("eglDestroyImageKHR");
    ctx->p_glEGLImageTargetRenderbufferStorageOES =
        (PFNGLEGLIMAGETARGETRENDERBUFFERSTORAGEOESPROC)eglGetProcAddress(
            "glEGLImageTargetRenderbufferStorageOES");
    if (!ctx->p_eglCreateImageKHR || !ctx->p_eglDestroyImageKHR ||
        !ctx->p_glEGLImageTargetRenderbufferStorageOES) {
        set_err("missing EGL_KHR_image_base or GL_OES_EGL_image extension");
        fip3d_destroy(ctx);
        return NULL;
    }

    ctx->body_prog = link_program(VS_COMMON, FS_BODY);
    if (!ctx->body_prog) {
        fip3d_destroy(ctx);
        return NULL;
    }
    ctx->screen_prog = link_program(VS_COMMON, FS_SCREEN);
    if (!ctx->screen_prog) {
        fip3d_destroy(ctx);
        return NULL;
    }

    ctx->u_body_model     = glGetUniformLocation(ctx->body_prog, "u_model");
    ctx->u_body_view      = glGetUniformLocation(ctx->body_prog, "u_view");
    ctx->u_body_proj      = glGetUniformLocation(ctx->body_prog, "u_proj");
    ctx->u_body_eye       = glGetUniformLocation(ctx->body_prog, "u_eye");
    ctx->u_body_color     = glGetUniformLocation(ctx->body_prog, "u_color");
    ctx->u_body_metallic  = glGetUniformLocation(ctx->body_prog, "u_metallic");
    ctx->u_body_roughness = glGetUniformLocation(ctx->body_prog, "u_roughness");
    ctx->u_body_has_tex   = glGetUniformLocation(ctx->body_prog, "u_has_tex");
    ctx->u_body_tex       = glGetUniformLocation(ctx->body_prog, "u_tex");

    ctx->u_scr_model   = glGetUniformLocation(ctx->screen_prog, "u_model");
    ctx->u_scr_view    = glGetUniformLocation(ctx->screen_prog, "u_view");
    ctx->u_scr_proj    = glGetUniformLocation(ctx->screen_prog, "u_proj");
    ctx->u_scr_eye     = glGetUniformLocation(ctx->screen_prog, "u_eye");
    ctx->u_scr_rot     = glGetUniformLocation(ctx->screen_prog, "u_rot");
    ctx->u_scr_tex     = glGetUniformLocation(ctx->screen_prog, "u_tex");
    ctx->u_scr_has_tex = glGetUniformLocation(ctx->screen_prog, "u_has_tex");

    glGenTextures(1, &ctx->screen_tex);
    glBindTexture(GL_TEXTURE_2D, ctx->screen_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

    for (int i = 0; i < FIP3D_NUM_SLOTS; ++i) {
        if (init_slot(ctx, &ctx->slots[i]) != 0) {
            fip3d_destroy(ctx);
            return NULL;
        }
    }

    return ctx;
}

void fip3d_destroy(fip3d_ctx *ctx) {
    if (!ctx) return;

    if (ctx->dpy != EGL_NO_DISPLAY && ctx->egl_ctx != EGL_NO_CONTEXT) {
        eglMakeCurrent(ctx->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx->egl_ctx);
        for (int i = 0; i < ctx->num_parts; ++i) {
            if (ctx->parts[i].static_tex) glDeleteTextures(1, &ctx->parts[i].static_tex);
            if (ctx->parts[i].ibo) glDeleteBuffers(1, &ctx->parts[i].ibo);
            if (ctx->parts[i].vbo) glDeleteBuffers(1, &ctx->parts[i].vbo);
            if (ctx->parts[i].vao) glDeleteVertexArrays(1, &ctx->parts[i].vao);
        }
        if (ctx->screen_tex) glDeleteTextures(1, &ctx->screen_tex);
        if (ctx->body_prog) glDeleteProgram(ctx->body_prog);
        if (ctx->screen_prog) glDeleteProgram(ctx->screen_prog);
        for (int i = 0; i < FIP3D_NUM_SLOTS; ++i) {
            fip3d_slot *s = &ctx->slots[i];
            if (s->fbo) glDeleteFramebuffers(1, &s->fbo);
            if (s->depth_rb) glDeleteRenderbuffers(1, &s->depth_rb);
            if (s->color_rb) glDeleteRenderbuffers(1, &s->color_rb);
            if (s->egl_img != EGL_NO_IMAGE_KHR && ctx->p_eglDestroyImageKHR) {
                ctx->p_eglDestroyImageKHR(ctx->dpy, s->egl_img);
            }
        }
        eglMakeCurrent(ctx->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(ctx->dpy, ctx->egl_ctx);
    }

    if (ctx->dpy != EGL_NO_DISPLAY) {
        eglTerminate(ctx->dpy);
    }

    for (int i = 0; i < FIP3D_NUM_SLOTS; ++i) {
        if (ctx->slots[i].dmabuf_fd >= 0) close(ctx->slots[i].dmabuf_fd);
        if (ctx->slots[i].bo) gbm_bo_destroy(ctx->slots[i].bo);
    }
    if (ctx->gbm) gbm_device_destroy(ctx->gbm);
    if (ctx->drm_fd >= 0) close(ctx->drm_fd);
    free(ctx);
}

int fip3d_get_slot_dmabuf(
    fip3d_ctx *ctx,
    int slot,
    int *out_fd,
    uint32_t *out_stride,
    uint32_t *out_offset,
    uint32_t *out_width,
    uint32_t *out_height,
    uint32_t *out_format) {
    if (!ctx || slot < 0 || slot >= FIP3D_NUM_SLOTS) {
        set_err("invalid slot %d", slot);
        return -1;
    }
    fip3d_slot *s = &ctx->slots[slot];
    int fd = dup(s->dmabuf_fd);
    if (fd < 0) {
        set_err("dup(dmabuf_fd) failed: %s", strerror(errno));
        return -1;
    }
    if (out_fd) *out_fd = fd;
    if (out_stride) *out_stride = s->stride;
    if (out_offset) *out_offset = s->offset;
    if (out_width) *out_width = (uint32_t)ctx->total_w;
    if (out_height) *out_height = (uint32_t)ctx->total_h;
    if (out_format) *out_format = DRM_FORMAT_ABGR8888;
    return 0;
}

int fip3d_add_part(
    fip3d_ctx *ctx,
    const float *vertices,
    const float *normals,
    const float *uvs,
    int num_verts,
    const uint32_t *indices,
    int num_indices,
    const float base_color_srgb[4],
    float metallic,
    float roughness,
    int is_screen,
    int is_blend,
    const uint8_t *tex_rgba,
    int tex_w,
    int tex_h) {
    if (!ctx || ctx->num_parts >= FIP3D_MAX_PARTS || num_verts <= 0 || num_indices <= 0) {
        set_err("invalid part parameters");
        return -1;
    }
    eglMakeCurrent(ctx->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx->egl_ctx);

    float *interleaved = (float *)malloc((size_t)num_verts * 8 * sizeof(float));
    if (!interleaved) {
        set_err("out of memory allocating interleaved VBO");
        return -1;
    }
    for (int i = 0; i < num_verts; ++i) {
        float *dst = interleaved + i * 8;
        dst[0] = vertices[i * 3 + 0];
        dst[1] = vertices[i * 3 + 1];
        dst[2] = vertices[i * 3 + 2];
        dst[3] = normals[i * 3 + 0];
        dst[4] = normals[i * 3 + 1];
        dst[5] = normals[i * 3 + 2];
        dst[6] = uvs[i * 2 + 0];
        dst[7] = uvs[i * 2 + 1];
    }

    int idx = ctx->num_parts;
    fip3d_part *p = &ctx->parts[idx];
    memset(p, 0, sizeof(*p));
    p->num_indices = (GLsizei)num_indices;
    memcpy(p->base_color, base_color_srgb, sizeof(p->base_color));
    p->metallic = metallic;
    p->roughness = roughness;
    p->is_screen = is_screen ? 1 : 0;
    p->is_blend = is_blend ? 1 : 0;

    glGenVertexArrays(1, &p->vao);
    glBindVertexArray(p->vao);

    glGenBuffers(1, &p->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, p->vbo);
    glBufferData(
        GL_ARRAY_BUFFER,
        (GLsizeiptr)((size_t)num_verts * 8 * sizeof(float)),
        interleaved,
        GL_STATIC_DRAW);
    free(interleaved);

    glGenBuffers(1, &p->ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, p->ibo);
    glBufferData(
        GL_ELEMENT_ARRAY_BUFFER,
        (GLsizeiptr)((size_t)num_indices * sizeof(uint32_t)),
        indices,
        GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8 * (GLsizei)sizeof(float), (void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(
        1, 3, GL_FLOAT, GL_FALSE, 8 * (GLsizei)sizeof(float), (void *)(3 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(
        2, 2, GL_FLOAT, GL_FALSE, 8 * (GLsizei)sizeof(float), (void *)(6 * sizeof(float)));

    glBindVertexArray(0);

    if (tex_rgba && tex_w > 0 && tex_h > 0 && !p->is_screen) {
        glGenTextures(1, &p->static_tex);
        glBindTexture(GL_TEXTURE_2D, p->static_tex);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA8, tex_w, tex_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, tex_rgba);
        glGenerateMipmap(GL_TEXTURE_2D);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    ctx->num_parts++;
    return idx;
}

int fip3d_update_screen_texture(
    fip3d_ctx *ctx,
    const uint8_t *rgba,
    int width,
    int height) {
    if (!ctx || !rgba || width <= 0 || height <= 0) {
        set_err("invalid screen texture");
        return -1;
    }
    eglMakeCurrent(ctx->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx->egl_ctx);
    glBindTexture(GL_TEXTURE_2D, ctx->screen_tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (width != ctx->screen_tex_w || height != ctx->screen_tex_h) {
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        ctx->screen_tex_w = width;
        ctx->screen_tex_h = height;
    } else {
        glTexSubImage2D(
            GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    }
    glGenerateMipmap(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);
    return 0;
}

static void draw_eye(
    fip3d_ctx *ctx,
    int vp_x,
    int vp_y,
    int vp_w,
    int vp_h,
    const float model_col[16],
    const float view_col[16],
    const float proj_col[16],
    const float eye_world[3],
    int screen_rot) {
    glViewport(vp_x, vp_y, vp_w, vp_h);
    glDisable(GL_CULL_FACE);

    /* Pass 1: opaque body parts */
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glUseProgram(ctx->body_prog);
    glUniformMatrix4fv(ctx->u_body_model, 1, GL_FALSE, model_col);
    glUniformMatrix4fv(ctx->u_body_view, 1, GL_FALSE, view_col);
    glUniformMatrix4fv(ctx->u_body_proj, 1, GL_FALSE, proj_col);
    glUniform3fv(ctx->u_body_eye, 1, eye_world);
    glUniform1i(ctx->u_body_tex, 0);
    glActiveTexture(GL_TEXTURE0);

    for (int i = 0; i < ctx->num_parts; ++i) {
        const fip3d_part *p = &ctx->parts[i];
        if (p->is_screen || p->is_blend) continue;
        glUniform4fv(ctx->u_body_color, 1, p->base_color);
        glUniform1f(ctx->u_body_metallic, p->metallic);
        glUniform1f(ctx->u_body_roughness, p->roughness);
        if (p->static_tex) {
            glBindTexture(GL_TEXTURE_2D, p->static_tex);
            glUniform1i(ctx->u_body_has_tex, 1);
        } else {
            glUniform1i(ctx->u_body_has_tex, 0);
        }
        glBindVertexArray(p->vao);
        glDrawElements(GL_TRIANGLES, p->num_indices, GL_UNSIGNED_INT, 0);
    }

    /* Pass 2: emissive OLED screen.001 */
    glUseProgram(ctx->screen_prog);
    glUniformMatrix4fv(ctx->u_scr_model, 1, GL_FALSE, model_col);
    glUniformMatrix4fv(ctx->u_scr_view, 1, GL_FALSE, view_col);
    glUniformMatrix4fv(ctx->u_scr_proj, 1, GL_FALSE, proj_col);
    glUniform3fv(ctx->u_scr_eye, 1, eye_world);
    glUniform1i(ctx->u_scr_rot, screen_rot);
    glUniform1i(ctx->u_scr_tex, 0);
    glUniform1i(ctx->u_scr_has_tex, ctx->screen_tex_w > 0 ? 1 : 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, ctx->screen_tex);

    for (int i = 0; i < ctx->num_parts; ++i) {
        const fip3d_part *p = &ctx->parts[i];
        if (!p->is_screen) continue;
        glBindVertexArray(p->vao);
        glDrawElements(GL_TRIANGLES, p->num_indices, GL_UNSIGNED_INT, 0);
    }

    /* Pass 3: transparent glass (front glass, camera lens glass) */
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glUseProgram(ctx->body_prog);
    glUniformMatrix4fv(ctx->u_body_model, 1, GL_FALSE, model_col);
    glUniformMatrix4fv(ctx->u_body_view, 1, GL_FALSE, view_col);
    glUniformMatrix4fv(ctx->u_body_proj, 1, GL_FALSE, proj_col);
    glUniform3fv(ctx->u_body_eye, 1, eye_world);
    glUniform1i(ctx->u_body_has_tex, 0);

    for (int i = 0; i < ctx->num_parts; ++i) {
        const fip3d_part *p = &ctx->parts[i];
        if (!p->is_blend || p->is_screen) continue;
        glUniform4fv(ctx->u_body_color, 1, p->base_color);
        glUniform1f(ctx->u_body_metallic, p->metallic);
        glUniform1f(ctx->u_body_roughness, p->roughness);
        glBindVertexArray(p->vao);
        glDrawElements(GL_TRIANGLES, p->num_indices, GL_UNSIGNED_INT, 0);
    }

    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glBindVertexArray(0);
}

int fip3d_render_sbs(
    fip3d_ctx *ctx,
    const float model_col[16],
    const float left_view_col[16],
    const float left_proj_col[16],
    const float right_view_col[16],
    const float right_proj_col[16],
    const float left_eye_world[3],
    const float right_eye_world[3],
    int screen_rot) {
    if (!ctx) return -1;
    eglMakeCurrent(ctx->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx->egl_ctx);

    int slot = ctx->next_slot % FIP3D_NUM_SLOTS;
    ctx->next_slot = (ctx->next_slot + 1) % FIP3D_NUM_SLOTS;

    glBindFramebuffer(GL_FRAMEBUFFER, ctx->slots[slot].fbo);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glViewport(0, 0, ctx->total_w, ctx->total_h);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    /* Left eye -> left half [0, eye_w) */
    draw_eye(
        ctx, 0, 0, ctx->eye_w, ctx->eye_h,
        model_col, left_view_col, left_proj_col, left_eye_world, screen_rot);

    /* Right eye -> right half [eye_w, 2*eye_w) */
    draw_eye(
        ctx, ctx->eye_w, 0, ctx->eye_w, ctx->eye_h,
        model_col, right_view_col, right_proj_col, right_eye_world, screen_rot);

    glFinish();
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    return slot;
}

int fip3d_readback_slot(fip3d_ctx *ctx, int slot, uint8_t *out_rgba) {
    if (!ctx || !out_rgba || slot < 0 || slot >= FIP3D_NUM_SLOTS) {
        set_err("invalid readback args");
        return -1;
    }
    fip3d_slot *s = &ctx->slots[slot];
    uint32_t stride = 0;
    void *map_data = NULL;
    void *ptr = gbm_bo_map(
        s->bo,
        0, 0,
        (uint32_t)ctx->total_w, (uint32_t)ctx->total_h,
        GBM_BO_TRANSFER_READ,
        &stride,
        &map_data);
    if (!ptr) {
        set_err("gbm_bo_map(READ) failed");
        return -1;
    }
    size_t row_bytes = (size_t)ctx->total_w * 4;
    const uint8_t *src = (const uint8_t *)ptr;
    for (int y = 0; y < ctx->total_h; ++y) {
        memcpy(out_rgba + (size_t)y * row_bytes, src + (size_t)y * stride, row_bytes);
    }
    gbm_bo_unmap(s->bo, map_data);
    return 0;
}
