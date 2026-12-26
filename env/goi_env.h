#pragma once

// the batch env's C ABI, built as libgoi_env

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GoiEnv GoiEnv;

int goi_env_obs_size(void);
const char *goi_env_error(const GoiEnv *e);
void goi_env_destroy(GoiEnv *e);
GoiEnv *goi_env_create(const char *dir, const char *curves, const char *hand, int n, int threads);
int goi_env_step(GoiEnv *e, const float *actions, const int *hold, const unsigned char *reset, float *obs);

#ifdef __cplusplus
}
#endif
