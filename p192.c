/* Jacobian scalar multiplication on secp192r1 / prime192v1 (P-192).
 *
 * p = 2^192 - 2^64 - 1, a = -3. Field elements are three 64-bit limbs, least
 * significant first. Reduction uses 2^192 = 2^64 + 1 (mod p) twice, which leaves
 * a value below 2^193, so at most one conditional subtraction of p remains.
 *
 * The group law is Jacobian throughout; only the final result is converted to
 * affine, so a whole scalar multiplication needs one modular inversion instead
 * of one per step.
 */
#include <stdint.h>
#include <string.h>

typedef struct { uint64_t v[3]; } fe;

static const uint64_t PM[3] = {
    0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL
};
/* p - 2, the Fermat exponent */
static const uint64_t PM2[3] = {
    0xFFFFFFFFFFFFFFFDULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL
};
/* curve b */
static const fe CB = {{
    0xFEB8DEECC146B9B1ULL, 0x0FA7E9AB72243049ULL, 0x64210519E59C80E7ULL
}};

static void fe_zero(fe *r) { r->v[0] = r->v[1] = r->v[2] = 0; }
static void fe_one(fe *r) { r->v[0] = 1; r->v[1] = r->v[2] = 0; }
static int fe_is_zero(const fe *a) { return (a->v[0] | a->v[1] | a->v[2]) == 0; }

static int ge_p(const uint64_t u[6])
{
    if (u[3] | u[4] | u[5]) return 1;
    for (int i = 2; i >= 0; i--) {
        if (u[i] > PM[i]) return 1;
        if (u[i] < PM[i]) return 0;
    }
    return 1;
}

static void sub_p(uint64_t u[6])
{
    unsigned __int128 br = 0;
    for (int i = 0; i < 3; i++) {
        unsigned __int128 cur = (unsigned __int128)u[i] - PM[i] - br;
        u[i] = (uint64_t)cur;
        br = (cur >> 64) & 1;
    }
    for (int i = 3; i < 6 && br; i++) {
        unsigned __int128 cur = (unsigned __int128)u[i] - br;
        u[i] = (uint64_t)cur;
        br = (cur >> 64) & 1;
    }
}

static void fe_reduce(fe *r, const uint64_t t[6])
{
    uint64_t u[6] = {t[0], t[1], t[2], t[3], t[4], t[5]};
    for (int round = 0; round < 2; round++) {
        uint64_t h0 = u[3], h1 = u[4], h2 = u[5];
        uint64_t n[6] = {u[0], u[1], u[2], 0, 0, 0};
        unsigned __int128 c;
        c = (unsigned __int128)n[0] + h0; n[0] = (uint64_t)c; c >>= 64;
        c += (unsigned __int128)n[1] + h1; n[1] = (uint64_t)c; c >>= 64;
        c += (unsigned __int128)n[2] + h2; n[2] = (uint64_t)c; c >>= 64;
        c += n[3]; n[3] = (uint64_t)c; c >>= 64;
        c += n[4]; n[4] = (uint64_t)c; c >>= 64;
        n[5] += (uint64_t)c;
        c = (unsigned __int128)n[1] + h0; n[1] = (uint64_t)c; c >>= 64;
        c += (unsigned __int128)n[2] + h1; n[2] = (uint64_t)c; c >>= 64;
        c += (unsigned __int128)n[3] + h2; n[3] = (uint64_t)c; c >>= 64;
        c += n[4]; n[4] = (uint64_t)c; c >>= 64;
        n[5] += (uint64_t)c;
        memcpy(u, n, sizeof u);
    }
    while (ge_p(u)) sub_p(u);
    r->v[0] = u[0]; r->v[1] = u[1]; r->v[2] = u[2];
}

static void fe_add(fe *r, const fe *a, const fe *b)
{
    uint64_t u[6] = {0, 0, 0, 0, 0, 0};
    unsigned __int128 c = 0;
    for (int i = 0; i < 3; i++) {
        c += (unsigned __int128)a->v[i] + b->v[i];
        u[i] = (uint64_t)c;
        c >>= 64;
    }
    u[3] = (uint64_t)c;
    if (ge_p(u)) sub_p(u);
    r->v[0] = u[0]; r->v[1] = u[1]; r->v[2] = u[2];
}

static void fe_sub(fe *r, const fe *a, const fe *b)
{
    uint64_t t[3];
    unsigned __int128 br = 0;
    for (int i = 0; i < 3; i++) {
        unsigned __int128 cur = (unsigned __int128)a->v[i] - b->v[i] - br;
        t[i] = (uint64_t)cur;
        br = (cur >> 64) & 1;
    }
    if (br) {
        unsigned __int128 c = 0;
        for (int i = 0; i < 3; i++) {
            c += (unsigned __int128)t[i] + PM[i];
            t[i] = (uint64_t)c;
            c >>= 64;
        }
    }
    r->v[0] = t[0]; r->v[1] = t[1]; r->v[2] = t[2];
}

static void fe_mul(fe *r, const fe *a, const fe *b)
{
    uint64_t t[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 3; i++) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 3; j++) {
            unsigned __int128 cur = (unsigned __int128)a->v[i] * b->v[j] + t[i + j] + carry;
            t[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
        t[i + 3] = (uint64_t)carry;
    }
    fe_reduce(r, t);
}

static void fe_sqr(fe *r, const fe *a) { fe_mul(r, a, a); }

static void fe_mulu(fe *r, const fe *a, uint64_t k)
{
    uint64_t t[6] = {0, 0, 0, 0, 0, 0};
    unsigned __int128 carry = 0;
    for (int i = 0; i < 3; i++) {
        unsigned __int128 cur = (unsigned __int128)a->v[i] * k + carry;
        t[i] = (uint64_t)cur;
        carry = cur >> 64;
    }
    t[3] = (uint64_t)carry;
    fe_reduce(r, t);
}

static void fe_inv(fe *r, const fe *a)
{
    fe base = *a, acc;
    fe_one(&acc);
    for (int i = 191; i >= 0; i--) {
        fe_sqr(&acc, &acc);
        if ((PM2[i / 64] >> (i % 64)) & 1) fe_mul(&acc, &acc, &base);
    }
    *r = acc;
}

static void fe_from_be(fe *r, const uint8_t *b)
{
    for (int i = 0; i < 3; i++) {
        uint64_t v = 0;
        for (int j = 0; j < 8; j++) v = (v << 8) | b[i * 8 + j];
        r->v[2 - i] = v;
    }
}

static void fe_to_be(uint8_t *b, const fe *a)
{
    for (int i = 0; i < 3; i++) {
        uint64_t v = a->v[2 - i];
        for (int j = 7; j >= 0; j--) { b[i * 8 + j] = (uint8_t)(v & 0xFF); v >>= 8; }
    }
}

static int on_curve(const fe *x, const fe *y)
{
    fe t, rhs;
    fe_sqr(&t, x);
    fe_mul(&t, &t, x);              /* x^3 */
    fe_mulu(&rhs, x, 3);
    fe_sub(&t, &t, &rhs);           /* x^3 - 3x */
    fe_add(&t, &t, &CB);
    fe_sqr(&rhs, y);
    return memcmp(&t, &rhs, sizeof(fe)) == 0;
}

/* dbl-2001-b, the a = -3 doubling. Z = 0 (infinity) is a fixed point. */
static void jac_double(fe *X, fe *Y, fe *Z)
{
    fe delta, gamma, beta, alpha, t1, t2, x3, y3, z3;
    fe_sqr(&delta, Z);
    fe_sqr(&gamma, Y);
    fe_mul(&beta, X, &gamma);
    fe_sub(&t1, X, &delta);
    fe_add(&t2, X, &delta);
    fe_mul(&alpha, &t1, &t2);
    fe_mulu(&alpha, &alpha, 3);
    fe_sqr(&x3, &alpha);
    fe_mulu(&t1, &beta, 8);
    fe_sub(&x3, &x3, &t1);
    fe_add(&z3, Y, Z);
    fe_sqr(&z3, &z3);
    fe_sub(&z3, &z3, &gamma);
    fe_sub(&z3, &z3, &delta);
    fe_mulu(&t1, &beta, 4);
    fe_sub(&t1, &t1, &x3);
    fe_mul(&y3, &alpha, &t1);
    fe_sqr(&t2, &gamma);
    fe_mulu(&t2, &t2, 8);
    fe_sub(&y3, &y3, &t2);
    *X = x3; *Y = y3; *Z = z3;
}

/* madd-2007-bl: Jacobian (X,Y,Z) plus affine (px,py). */
static void jac_add_affine(fe *X, fe *Y, fe *Z, const fe *px, const fe *py)
{
    fe z1z1, u2, s2, h, r, hh, i, j, v, t, x3, y3, z3;
    if (fe_is_zero(Z)) { *X = *px; *Y = *py; fe_one(Z); return; }
    fe_sqr(&z1z1, Z);
    fe_mul(&u2, px, &z1z1);
    fe_mul(&s2, py, Z);
    fe_mul(&s2, &s2, &z1z1);
    fe_sub(&h, &u2, X);
    fe_sub(&r, &s2, Y);
    fe_add(&r, &r, &r);
    if (fe_is_zero(&h)) {
        if (fe_is_zero(&r)) { jac_double(X, Y, Z); return; }
        fe_zero(Z);
        return;
    }
    fe_sqr(&hh, &h);
    fe_mulu(&i, &hh, 4);
    fe_mul(&j, &h, &i);
    fe_mul(&v, X, &i);
    fe_sqr(&x3, &r);
    fe_sub(&x3, &x3, &j);
    fe_add(&t, &v, &v);
    fe_sub(&x3, &x3, &t);
    fe_sub(&y3, &v, &x3);
    fe_mul(&y3, &r, &y3);
    fe_mul(&t, Y, &j);
    fe_add(&t, &t, &t);
    fe_sub(&y3, &y3, &t);
    fe_add(&z3, Z, &h);
    fe_sqr(&z3, &z3);
    fe_sub(&z3, &z3, &z1z1);
    fe_sub(&z3, &z3, &hh);
    *X = x3; *Y = y3; *Z = z3;
}

/* out = n * (x,y), affine. Returns 0 on success, 1 if the input is not on the
 * curve. The point at infinity is encoded as (0,0), matching fastecdsa. */
static int p192_mul_one(const uint8_t *in, const uint64_t k[3], uint8_t *out)
{
    fe px, py, X, Y, Z;
    fe_from_be(&px, in);
    fe_from_be(&py, in + 24);
    if (!on_curve(&px, &py)) return 1;
    fe_zero(&X); fe_zero(&Y); fe_zero(&Z);
    int started = 0;
    for (int i = 191; i >= 0; i--) {
        if (started) jac_double(&X, &Y, &Z);
        if ((k[i / 64] >> (i % 64)) & 1) {
            if (!started) { X = px; Y = py; fe_one(&Z); started = 1; }
            else jac_add_affine(&X, &Y, &Z, &px, &py);
        }
    }
    if (!started || fe_is_zero(&Z)) {
        memset(out, 0, 48);
        return 0;
    }
    fe zi, zi2;
    fe_inv(&zi, &Z);
    fe_sqr(&zi2, &zi);
    fe_mul(&X, &X, &zi2);
    fe_mul(&zi2, &zi2, &zi);
    fe_mul(&Y, &Y, &zi2);
    fe_to_be(out, &X);
    fe_to_be(out + 24, &Y);
    return 0;
}

int p192_mul_batch(const uint8_t *in, const uint8_t *scalar_be, uint8_t *out, int n)
{
    uint64_t k[3];
    fe kfe;
    fe_from_be(&kfe, scalar_be);
    memcpy(k, kfe.v, sizeof k);
    int bad = 0;
    for (int i = 0; i < n; i++)
        bad += p192_mul_one(in + 48 * (size_t)i, k, out + 48 * (size_t)i);
    return bad;
}

int p192_mul(const uint8_t *in, const uint8_t *scalar_be, uint8_t *out)
{
    return p192_mul_batch(in, scalar_be, out, 1);
}

/* field-op hooks, used only by the verification script */
void p192_fe_ops(const uint8_t *a, const uint8_t *b, uint8_t *mul, uint8_t *add,
                 uint8_t *sub, uint8_t *inv)
{
    fe x, y, r;
    fe_from_be(&x, a);
    fe_from_be(&y, b);
    fe_mul(&r, &x, &y); fe_to_be(mul, &r);
    fe_add(&r, &x, &y); fe_to_be(add, &r);
    fe_sub(&r, &x, &y); fe_to_be(sub, &r);
    fe_inv(&r, &x); fe_to_be(inv, &r);
}