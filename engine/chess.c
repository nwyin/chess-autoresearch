#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NUM_SQUARES 64
#define NUM_ACTIONS 4672
#define MAX_LEGAL_MOVES 256
#define MAX_HIST 1024

enum Color { WHITE = 0, BLACK = 1 };
enum Piece { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5, NO_PIECE = 6 };
enum MoveFlag { MV_NORMAL = 0, MV_DOUBLE_PUSH = 1, MV_EP = 2, MV_CASTLE_K = 3, MV_CASTLE_Q = 4 };
enum Status {
    STATUS_ONGOING = 0,
    STATUS_WHITE_WIN = 1,
    STATUS_BLACK_WIN = 2,
    STATUS_DRAW_STALEMATE = 3,
    STATUS_DRAW_50MOVE = 4,
    STATUS_DRAW_REPETITION = 5,
    STATUS_DRAW_INSUFFICIENT = 6,
    STATUS_DRAW_MAXPLY = 7
};

/* Directions: 0:N(+8), 1:S(-8), 2:E(+1), 3:W(-1), 4:NE(+9), 5:NW(+7), 6:SE(-7), 7:SW(-9) */
static uint64_t KNIGHT_ATT[NUM_SQUARES];
static uint64_t KING_ATT[NUM_SQUARES];
static uint64_t PAWN_ATT[2][NUM_SQUARES];
static uint64_t RAY_MASK[8][NUM_SQUARES];
static uint8_t CASTLE_MASK[NUM_SQUARES];
static uint64_t ZOBRIST_PIECE[2][6][NUM_SQUARES];
static uint64_t ZOBRIST_STM;
static uint64_t ZOBRIST_CASTLE[16];
static uint64_t ZOBRIST_EP[8];
static int TABLES_READY = 0;

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline int flip_sq(int sq) {
    return sq ^ 56;
}

static inline int abs_i(int x) {
    return x < 0 ? -x : x;
}

void ch_init_tables(void) {
    if (TABLES_READY) return;

    const int dr[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int df[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const int kdr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
    const int kdf[8] = {1, -1, 2, -2, 2, -2, 1, -1};

    for (int sq = 0; sq < NUM_SQUARES; sq++) {
        int r = sq >> 3;
        int f = sq & 7;
        CASTLE_MASK[sq] = 15;

        uint64_t kn = 0, ki = 0;
        for (int i = 0; i < 8; i++) {
            int nr = r + kdr[i], nf = f + kdf[i];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
                kn |= (1ULL << (nr * 8 + nf));
            }
            int kr = r + dr[i], kf = f + df[i];
            if (kr >= 0 && kr < 8 && kf >= 0 && kf < 8) {
                ki |= (1ULL << (kr * 8 + kf));
            }
        }
        KNIGHT_ATT[sq] = kn;
        KING_ATT[sq] = ki;

        uint64_t wp = 0, bp = 0;
        if (r + 1 < 8) {
            if (f - 1 >= 0) wp |= (1ULL << ((r + 1) * 8 + (f - 1)));
            if (f + 1 < 8)  wp |= (1ULL << ((r + 1) * 8 + (f + 1)));
        }
        if (r - 1 >= 0) {
            if (f - 1 >= 0) bp |= (1ULL << ((r - 1) * 8 + (f - 1)));
            if (f + 1 < 8)  bp |= (1ULL << ((r - 1) * 8 + (f + 1)));
        }
        PAWN_ATT[WHITE][sq] = wp;
        PAWN_ATT[BLACK][sq] = bp;

        for (int d = 0; d < 8; d++) {
            uint64_t ray = 0;
            int cr = r + dr[d], cf = f + df[d];
            while (cr >= 0 && cr < 8 && cf >= 0 && cf < 8) {
                ray |= (1ULL << (cr * 8 + cf));
                cr += dr[d];
                cf += df[d];
            }
            RAY_MASK[d][sq] = ray;
        }
    }

    CASTLE_MASK[0]  &= (uint8_t)~2;   /* a1: WQ */
    CASTLE_MASK[4]  &= (uint8_t)~3;   /* e1: WK | WQ */
    CASTLE_MASK[7]  &= (uint8_t)~1;   /* h1: WK */
    CASTLE_MASK[56] &= (uint8_t)~8;   /* a8: BQ */
    CASTLE_MASK[60] &= (uint8_t)~12;  /* e8: BK | BQ */
    CASTLE_MASK[63] &= (uint8_t)~4;   /* h8: BK */

    uint64_t zseed = 0x9e3779b97f4a7c15ULL;
    for (int c = 0; c < 2; c++) {
        for (int p = 0; p < 6; p++) {
            for (int sq = 0; sq < NUM_SQUARES; sq++) {
                ZOBRIST_PIECE[c][p][sq] = splitmix64(&zseed);
            }
        }
    }
    ZOBRIST_STM = splitmix64(&zseed);
    for (int i = 0; i < 16; i++) {
        ZOBRIST_CASTLE[i] = splitmix64(&zseed);
    }
    for (int i = 0; i < 8; i++) {
        ZOBRIST_EP[i] = splitmix64(&zseed);
    }
    TABLES_READY = 1;
}

static inline uint64_t ray_attacks_pos(int sq, int dir, uint64_t occ) {
    uint64_t ray = RAY_MASK[dir][sq];
    uint64_t blockers = ray & occ;
    if (blockers) {
        int bsq = __builtin_ctzll(blockers);
        ray ^= RAY_MASK[dir][bsq];
    }
    return ray;
}

static inline uint64_t ray_attacks_neg(int sq, int dir, uint64_t occ) {
    uint64_t ray = RAY_MASK[dir][sq];
    uint64_t blockers = ray & occ;
    if (blockers) {
        int bsq = 63 - __builtin_clzll(blockers);
        ray ^= RAY_MASK[dir][bsq];
    }
    return ray;
}

static inline uint64_t ortho_attacks(int sq, uint64_t occ) {
    return ray_attacks_pos(sq, 0, occ) | ray_attacks_neg(sq, 1, occ) |
           ray_attacks_pos(sq, 2, occ) | ray_attacks_neg(sq, 3, occ);
}

static inline uint64_t diag_attacks(int sq, uint64_t occ) {
    return ray_attacks_pos(sq, 4, occ) | ray_attacks_pos(sq, 5, occ) |
           ray_attacks_neg(sq, 6, occ) | ray_attacks_neg(sq, 7, occ);
}

typedef struct {
    uint64_t bb[2][6];
    uint64_t occ[2];
    int stm;
    uint8_t castling; /* 1:WK, 2:WQ, 4:BK, 8:BQ */
    int8_t ep_sq;     /* -1 or 0..63 */
} Board;

static inline void board_recompute_occ(Board *b) {
    for (int c = 0; c < 2; c++) {
        b->occ[c] = b->bb[c][0] | b->bb[c][1] | b->bb[c][2] |
                    b->bb[c][3] | b->bb[c][4] | b->bb[c][5];
    }
}

static void board_startpos(Board *b) {
    memset(b, 0, sizeof(*b));
    /* Rank 0: RNBQKBNR, Rank 1: PPPPPPPP */
    b->bb[WHITE][ROOK]   = (1ULL << 0) | (1ULL << 7);
    b->bb[WHITE][KNIGHT] = (1ULL << 1) | (1ULL << 6);
    b->bb[WHITE][BISHOP] = (1ULL << 2) | (1ULL << 5);
    b->bb[WHITE][QUEEN]  = (1ULL << 3);
    b->bb[WHITE][KING]   = (1ULL << 4);
    b->bb[WHITE][PAWN]   = 0xFFULL << 8;

    /* Rank 7: rnbqkbnr, Rank 6: pppppppp */
    b->bb[BLACK][ROOK]   = (1ULL << 56) | (1ULL << 63);
    b->bb[BLACK][KNIGHT] = (1ULL << 57) | (1ULL << 62);
    b->bb[BLACK][BISHOP] = (1ULL << 58) | (1ULL << 61);
    b->bb[BLACK][QUEEN]  = (1ULL << 59);
    b->bb[BLACK][KING]   = (1ULL << 60);
    b->bb[BLACK][PAWN]   = 0xFFULL << 48;

    board_recompute_occ(b);
    b->stm = WHITE;
    b->castling = 15;
    b->ep_sq = -1;
}

static int board_from_fen(Board *b, const char *fen) {
    memset(b, 0, sizeof(*b));
    b->ep_sq = -1;
    int r = 7, f = 0;
    const char *p = fen;

    while (*p && *p != ' ') {
        if (*p == '/') {
            if (f != 8 || r <= 0) return -1;
            r--;
            f = 0;
        } else if (*p >= '1' && *p <= '8') {
            f += (*p - '0');
            if (f > 8) return -1;
        } else {
            if (f >= 8) return -1;
            int sq = r * 8 + f;
            int c = (*p >= 'A' && *p <= 'Z') ? WHITE : BLACK;
            char ch = (*p >= 'A' && *p <= 'Z') ? *p : (char)(*p - 'a' + 'A');
            int piece = NO_PIECE;
            if (ch == 'P') piece = PAWN;
            else if (ch == 'N') piece = KNIGHT;
            else if (ch == 'B') piece = BISHOP;
            else if (ch == 'R') piece = ROOK;
            else if (ch == 'Q') piece = QUEEN;
            else if (ch == 'K') piece = KING;
            else return -1;
            b->bb[c][piece] |= (1ULL << sq);
            f++;
        }
        p++;
    }
    if (r != 0 || f != 8) return -1;

    while (*p == ' ') p++;
    if (*p == 'w') b->stm = WHITE;
    else if (*p == 'b') b->stm = BLACK;
    else return -1;
    p++;

    while (*p == ' ') p++;
    if (*p == '-') {
        b->castling = 0;
        p++;
    } else {
        while (*p && *p != ' ') {
            if (*p == 'K') b->castling |= 1;
            else if (*p == 'Q') b->castling |= 2;
            else if (*p == 'k') b->castling |= 4;
            else if (*p == 'q') b->castling |= 8;
            else return -1;
            p++;
        }
    }

    while (*p == ' ') p++;
    if (*p == '-') {
        b->ep_sq = -1;
        p++;
    } else if (p[0] >= 'a' && p[0] <= 'h' && (p[1] == '3' || p[1] == '6')) {
        int ef = p[0] - 'a';
        int er = p[1] - '1';
        b->ep_sq = (int8_t)(er * 8 + ef);
        p += 2;
    } else if (*p != '\0') {
        return -1;
    }

    board_recompute_occ(b);
    return 0;
}

static inline int is_square_attacked(const Board *b, int sq, int by_color) {
    uint64_t all_occ = b->occ[WHITE] | b->occ[BLACK];
    if (PAWN_ATT[by_color ^ 1][sq] & b->bb[by_color][PAWN]) return 1;
    if (KNIGHT_ATT[sq] & b->bb[by_color][KNIGHT]) return 1;
    if (KING_ATT[sq] & b->bb[by_color][KING]) return 1;
    if (ortho_attacks(sq, all_occ) & (b->bb[by_color][ROOK] | b->bb[by_color][QUEEN])) return 1;
    if (diag_attacks(sq, all_occ) & (b->bb[by_color][BISHOP] | b->bb[by_color][QUEEN])) return 1;
    return 0;
}

static inline int in_check(const Board *b, int color) {
    uint64_t kbb = b->bb[color][KING];
    assert(kbb != 0 && (kbb & (kbb - 1)) == 0);
    int ksq = __builtin_ctzll(kbb);
    return is_square_attacked(b, ksq, color ^ 1);
}

typedef struct {
    uint8_t from;
    uint8_t to;
    uint8_t promo; /* 0 or KNIGHT/BISHOP/ROOK/QUEEN */
    uint8_t flags; /* MV_* */
} Move;

static inline int move_to_action(Move m, int stm) {
    int cf = (stm == WHITE) ? m.from : flip_sq(m.from);
    int ct = (stm == WHITE) ? m.to : flip_sq(m.to);
    int dr = (ct >> 3) - (cf >> 3);
    int df = (ct & 7) - (cf & 7);
    int plane;

    if (m.promo == KNIGHT || m.promo == BISHOP || m.promo == ROOK) {
        int p_idx = (m.promo == KNIGHT) ? 0 : ((m.promo == BISHOP) ? 1 : 2);
        assert((cf >> 3) == 6 && (ct >> 3) == 7 && df >= -1 && df <= 1);
        plane = 64 + (df + 1) * 3 + p_idx;
    } else if (dr * dr + df * df == 5) {
        static const int KDR[8] = {2, 1, -1, -2, -2, -1, 1, 2};
        static const int KDF[8] = {1, 2, 2, 1, -1, -2, -2, -1};
        int k = 0;
        while (k < 8 && (KDR[k] != dr || KDF[k] != df)) k++;
        assert(k < 8);
        plane = 56 + k;
    } else {
        int sdr = (dr > 0) ? 1 : ((dr < 0) ? -1 : 0);
        int sdf = (df > 0) ? 1 : ((df < 0) ? -1 : 0);
        int adr = abs_i(dr);
        int adf = abs_i(df);
        int dist = adr > adf ? adr : adf;
        assert(dist >= 1 && dist <= 7);
        int dir = -1;
        if (sdr == 1 && sdf == 0) dir = 0;
        else if (sdr == 1 && sdf == 1) dir = 1;
        else if (sdr == 0 && sdf == 1) dir = 2;
        else if (sdr == -1 && sdf == 1) dir = 3;
        else if (sdr == -1 && sdf == 0) dir = 4;
        else if (sdr == -1 && sdf == -1) dir = 5;
        else if (sdr == 0 && sdf == -1) dir = 6;
        else if (sdr == 1 && sdf == -1) dir = 7;
        assert(dir >= 0);
        plane = dir * 7 + (dist - 1);
    }

    int act = cf * 73 + plane;
    assert(act >= 0 && act < NUM_ACTIONS);
    return act;
}

static inline int find_piece_at(const Board *b, int color, int sq) {
    uint64_t bit = 1ULL << sq;
    for (int p = 0; p < 6; p++) {
        if (b->bb[color][p] & bit) return p;
    }
    return NO_PIECE;
}

static inline void apply_board_move(Board *b, Move m, int *captured_out, int *moved_piece_out) {
    int us = b->stm;
    int them = us ^ 1;
    uint64_t from_bit = 1ULL << m.from;
    uint64_t to_bit = 1ULL << m.to;

    int moved = find_piece_at(b, us, m.from);
    assert(moved != NO_PIECE);
    if (moved_piece_out) *moved_piece_out = moved;

    int cap = NO_PIECE;
    if (m.flags == MV_EP) {
        int cap_sq = (us == WHITE) ? (m.to - 8) : (m.to + 8);
        uint64_t cap_bit = 1ULL << cap_sq;
        assert(b->bb[them][PAWN] & cap_bit);
        cap = PAWN;
        b->bb[them][PAWN] ^= cap_bit;
        b->occ[them] ^= cap_bit;
    } else if (b->occ[them] & to_bit) {
        cap = find_piece_at(b, them, m.to);
        assert(cap != NO_PIECE);
        b->bb[them][cap] ^= to_bit;
        b->occ[them] ^= to_bit;
    }
    if (captured_out) *captured_out = cap;

    b->bb[us][moved] ^= from_bit;
    if (m.promo != 0) {
        assert(moved == PAWN);
        b->bb[us][m.promo] |= to_bit;
    } else {
        b->bb[us][moved] |= to_bit;
    }
    b->occ[us] = (b->occ[us] ^ from_bit) | to_bit;

    if (m.flags == MV_CASTLE_K) {
        int rf = (us == WHITE) ? 7 : 63;
        int rt = (us == WHITE) ? 5 : 61;
        uint64_t rmask = (1ULL << rf) | (1ULL << rt);
        b->bb[us][ROOK] ^= rmask;
        b->occ[us] ^= rmask;
    } else if (m.flags == MV_CASTLE_Q) {
        int rf = (us == WHITE) ? 0 : 56;
        int rt = (us == WHITE) ? 3 : 59;
        uint64_t rmask = (1ULL << rf) | (1ULL << rt);
        b->bb[us][ROOK] ^= rmask;
        b->occ[us] ^= rmask;
    }

    b->ep_sq = (m.flags == MV_DOUBLE_PUSH) ? (int8_t)((m.from + m.to) >> 1) : -1;
    b->castling &= (uint8_t)(CASTLE_MASK[m.from] & CASTLE_MASK[m.to]);
    b->stm = them;
}

static int gen_legal_moves(const Board *b, Move *out) {
    int us = b->stm;
    int them = us ^ 1;
    uint64_t our_occ = b->occ[us];
    uint64_t their_occ = b->occ[them];
    uint64_t all_occ = our_occ | their_occ;
    int count = 0;

    #define TRY_PUSH(FR, TO, PR, FL) do { \
        Board tmp = *b; \
        Move mv = {(uint8_t)(FR), (uint8_t)(TO), (uint8_t)(PR), (uint8_t)(FL)}; \
        apply_board_move(&tmp, mv, NULL, NULL); \
        if (!in_check(&tmp, us)) { \
            out[count++] = mv; \
        } \
    } while (0)

    /* Pawns */
    uint64_t pawns = b->bb[us][PAWN];
    int promo_rank = (us == WHITE) ? 7 : 0;
    int start_rank = (us == WHITE) ? 1 : 6;
    int push_delta = (us == WHITE) ? 8 : -8;
    while (pawns) {
        int sq = __builtin_ctzll(pawns);
        pawns &= pawns - 1;
        int r = sq >> 3;
        int push_sq = sq + push_delta;
        if (push_sq >= 0 && push_sq < 64 && !(all_occ & (1ULL << push_sq))) {
            if ((push_sq >> 3) == promo_rank) {
                TRY_PUSH(sq, push_sq, QUEEN, MV_NORMAL);
                TRY_PUSH(sq, push_sq, ROOK, MV_NORMAL);
                TRY_PUSH(sq, push_sq, BISHOP, MV_NORMAL);
                TRY_PUSH(sq, push_sq, KNIGHT, MV_NORMAL);
            } else {
                TRY_PUSH(sq, push_sq, 0, MV_NORMAL);
                if (r == start_rank) {
                    int dbl_sq = sq + 2 * push_delta;
                    if (!(all_occ & (1ULL << dbl_sq))) {
                        TRY_PUSH(sq, dbl_sq, 0, MV_DOUBLE_PUSH);
                    }
                }
            }
        }
        uint64_t caps = PAWN_ATT[us][sq] & their_occ;
        while (caps) {
            int to = __builtin_ctzll(caps);
            caps &= caps - 1;
            if ((to >> 3) == promo_rank) {
                TRY_PUSH(sq, to, QUEEN, MV_NORMAL);
                TRY_PUSH(sq, to, ROOK, MV_NORMAL);
                TRY_PUSH(sq, to, BISHOP, MV_NORMAL);
                TRY_PUSH(sq, to, KNIGHT, MV_NORMAL);
            } else {
                TRY_PUSH(sq, to, 0, MV_NORMAL);
            }
        }
        if (b->ep_sq >= 0 && (PAWN_ATT[us][sq] & (1ULL << b->ep_sq))) {
            TRY_PUSH(sq, b->ep_sq, 0, MV_EP);
        }
    }

    /* Knights */
    uint64_t knights = b->bb[us][KNIGHT];
    while (knights) {
        int sq = __builtin_ctzll(knights);
        knights &= knights - 1;
        uint64_t att = KNIGHT_ATT[sq] & ~our_occ;
        while (att) {
            int to = __builtin_ctzll(att);
            att &= att - 1;
            TRY_PUSH(sq, to, 0, MV_NORMAL);
        }
    }

    /* Bishops */
    uint64_t bishops = b->bb[us][BISHOP];
    while (bishops) {
        int sq = __builtin_ctzll(bishops);
        bishops &= bishops - 1;
        uint64_t att = diag_attacks(sq, all_occ) & ~our_occ;
        while (att) {
            int to = __builtin_ctzll(att);
            att &= att - 1;
            TRY_PUSH(sq, to, 0, MV_NORMAL);
        }
    }

    /* Rooks */
    uint64_t rooks = b->bb[us][ROOK];
    while (rooks) {
        int sq = __builtin_ctzll(rooks);
        rooks &= rooks - 1;
        uint64_t att = ortho_attacks(sq, all_occ) & ~our_occ;
        while (att) {
            int to = __builtin_ctzll(att);
            att &= att - 1;
            TRY_PUSH(sq, to, 0, MV_NORMAL);
        }
    }

    /* Queens */
    uint64_t queens = b->bb[us][QUEEN];
    while (queens) {
        int sq = __builtin_ctzll(queens);
        queens &= queens - 1;
        uint64_t att = (ortho_attacks(sq, all_occ) | diag_attacks(sq, all_occ)) & ~our_occ;
        while (att) {
            int to = __builtin_ctzll(att);
            att &= att - 1;
            TRY_PUSH(sq, to, 0, MV_NORMAL);
        }
    }

    /* King */
    uint64_t kings = b->bb[us][KING];
    if (kings) {
        int sq = __builtin_ctzll(kings);
        uint64_t att = KING_ATT[sq] & ~our_occ;
        while (att) {
            int to = __builtin_ctzll(att);
            att &= att - 1;
            TRY_PUSH(sq, to, 0, MV_NORMAL);
        }

        if (us == WHITE && sq == 4) {
            if ((b->castling & 1) && !(all_occ & ((1ULL << 5) | (1ULL << 6)))) {
                if (!is_square_attacked(b, 4, BLACK) &&
                    !is_square_attacked(b, 5, BLACK) &&
                    !is_square_attacked(b, 6, BLACK)) {
                    TRY_PUSH(4, 6, 0, MV_CASTLE_K);
                }
            }
            if ((b->castling & 2) && !(all_occ & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3)))) {
                if (!is_square_attacked(b, 4, BLACK) &&
                    !is_square_attacked(b, 3, BLACK) &&
                    !is_square_attacked(b, 2, BLACK)) {
                    TRY_PUSH(4, 2, 0, MV_CASTLE_Q);
                }
            }
        } else if (us == BLACK && sq == 60) {
            if ((b->castling & 4) && !(all_occ & ((1ULL << 61) | (1ULL << 62)))) {
                if (!is_square_attacked(b, 60, WHITE) &&
                    !is_square_attacked(b, 61, WHITE) &&
                    !is_square_attacked(b, 62, WHITE)) {
                    TRY_PUSH(60, 62, 0, MV_CASTLE_K);
                }
            }
            if ((b->castling & 8) && !(all_occ & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59)))) {
                if (!is_square_attacked(b, 60, WHITE) &&
                    !is_square_attacked(b, 59, WHITE) &&
                    !is_square_attacked(b, 58, WHITE)) {
                    TRY_PUSH(60, 58, 0, MV_CASTLE_Q);
                }
            }
        }
    }

    #undef TRY_PUSH
    return count;
}

static uint64_t perft_rec(const Board *b, int depth) {
    if (depth == 0) return 1ULL;
    Move moves[MAX_LEGAL_MOVES];
    int n = gen_legal_moves(b, moves);
    if (depth == 1) return (uint64_t)n;
    uint64_t nodes = 0;
    for (int i = 0; i < n; i++) {
        Board next = *b;
        apply_board_move(&next, moves[i], NULL, NULL);
        nodes += perft_rec(&next, depth - 1);
    }
    return nodes;
}

uint64_t ch_perft(int depth) {
    ch_init_tables();
    Board b;
    board_startpos(&b);
    return perft_rec(&b, depth);
}

uint64_t ch_perft_fen(const char *fen, int depth) {
    ch_init_tables();
    Board b;
    if (board_from_fen(&b, fen) != 0) return UINT64_MAX;
    return perft_rec(&b, depth);
}

static inline uint64_t compute_zobrist(const Board *b) {
    uint64_t h = (b->stm == BLACK) ? ZOBRIST_STM : 0ULL;
    h ^= ZOBRIST_CASTLE[b->castling & 15];
    if (b->ep_sq >= 0 && (PAWN_ATT[b->stm ^ 1][b->ep_sq] & b->bb[b->stm][PAWN])) {
        h ^= ZOBRIST_EP[b->ep_sq & 7];
    }
    for (int c = 0; c < 2; c++) {
        for (int p = 0; p < 6; p++) {
            uint64_t x = b->bb[c][p];
            while (x) {
                int sq = __builtin_ctzll(x);
                x &= x - 1;
                h ^= ZOBRIST_PIECE[c][p][sq];
            }
        }
    }
    return h;
}

typedef struct {
    Board board;
    uint64_t hash;
    uint64_t hash_history[MAX_HIST];
    int hist_len;
    int halfmove;
    int ply;
    uint8_t status;
    Move legal_moves[MAX_LEGAL_MOVES];
    int num_legal;
} GameState;

typedef struct {
    int n;
    int max_ply;
    uint64_t rng;
    GameState *games;
} BatchHandle;

static int is_insufficient_material(const Board *b) {
    if (b->bb[WHITE][PAWN] || b->bb[BLACK][PAWN] ||
        b->bb[WHITE][ROOK] || b->bb[BLACK][ROOK] ||
        b->bb[WHITE][QUEEN] || b->bb[BLACK][QUEEN]) {
        return 0;
    }
    int wn = __builtin_popcountll(b->bb[WHITE][KNIGHT]);
    int bn = __builtin_popcountll(b->bb[BLACK][KNIGHT]);
    int wb = __builtin_popcountll(b->bb[WHITE][BISHOP]);
    int bb = __builtin_popcountll(b->bb[BLACK][BISHOP]);
    int total = wn + bn + wb + bb;
    if (total <= 1) return 1;
    if (total == 2 && wn == 0 && bn == 0 && wb == 1 && bb == 1) {
        const uint64_t light_sq = 0x55AA55AA55AA55AAULL;
        uint64_t all_b = b->bb[WHITE][BISHOP] | b->bb[BLACK][BISHOP];
        return ((all_b & light_sq) == all_b) || ((all_b & ~light_sq) == all_b);
    }
    return 0;
}

static int count_repetitions(const GameState *g) {
    int c = 0;
    for (int i = g->hist_len - 1; i >= 0; i -= 2) {
        if (g->hash_history[i] == g->hash) c++;
    }
    return c;
}

static void game_update_status(GameState *g, int max_ply) {
    g->num_legal = gen_legal_moves(&g->board, g->legal_moves);
    if (g->num_legal == 0) {
        if (in_check(&g->board, g->board.stm)) {
            g->status = (g->board.stm == BLACK) ? STATUS_WHITE_WIN : STATUS_BLACK_WIN;
        } else {
            g->status = STATUS_DRAW_STALEMATE;
        }
        return;
    }
    if (g->halfmove >= 100) {
        g->status = STATUS_DRAW_50MOVE;
        return;
    }
    if (count_repetitions(g) >= 3) {
        g->status = STATUS_DRAW_REPETITION;
        return;
    }
    if (is_insufficient_material(&g->board)) {
        g->status = STATUS_DRAW_INSUFFICIENT;
        return;
    }
    if (g->ply >= max_ply) {
        g->status = STATUS_DRAW_MAXPLY;
        return;
    }
    g->status = STATUS_ONGOING;
}

static void game_reset(GameState *g, int max_ply) {
    board_startpos(&g->board);
    g->hash = compute_zobrist(&g->board);
    g->hist_len = 1;
    g->hash_history[0] = g->hash;
    g->halfmove = 0;
    g->ply = 0;
    game_update_status(g, max_ply);
}

static int game_step_action(GameState *g, int32_t action, int max_ply) {
    assert(g->status == STATUS_ONGOING);
    int found = -1;
    for (int i = 0; i < g->num_legal; i++) {
        if (move_to_action(g->legal_moves[i], g->board.stm) == action) {
            found = i;
            break;
        }
    }
    if (found < 0) {
        return -1;
    }
    Move m = g->legal_moves[found];
    int cap = NO_PIECE, moved = NO_PIECE;
    apply_board_move(&g->board, m, &cap, &moved);

    if (moved == PAWN || cap != NO_PIECE) g->halfmove = 0;
    else g->halfmove++;
    g->ply++;

    g->hash = compute_zobrist(&g->board);
    assert(g->hist_len < MAX_HIST);
    g->hash_history[g->hist_len++] = g->hash;

    game_update_status(g, max_ply);
    return 0;
}

BatchHandle* ch_batch_create(int n, int max_ply, uint64_t seed) {
    ch_init_tables();
    assert(n > 0 && max_ply > 0 && max_ply < MAX_HIST - 4);
    BatchHandle *h = (BatchHandle*)calloc(1, sizeof(BatchHandle));
    assert(h != NULL);
    h->n = n;
    h->max_ply = max_ply;
    h->rng = seed ? seed : 0x123456789abcdef0ULL;
    h->games = (GameState*)calloc((size_t)n, sizeof(GameState));
    assert(h->games != NULL);
    for (int i = 0; i < n; i++) {
        game_reset(&h->games[i], max_ply);
    }
    return h;
}

void ch_batch_destroy(BatchHandle *h) {
    if (!h) return;
    free(h->games);
    free(h);
}

void ch_batch_reset(BatchHandle *h, const uint8_t *mask) {
    for (int i = 0; i < h->n; i++) {
        if (mask == NULL || mask[i] != 0) {
            game_reset(&h->games[i], h->max_ply);
        }
    }
}

void ch_batch_reset_openings(BatchHandle *h, int num_openings,
                             const int32_t *ply1_actions, const int32_t *ply2_actions) {
    assert(num_openings > 0);
    for (int i = 0; i < h->n; i++) {
        int oi = i % num_openings;
        game_reset(&h->games[i], h->max_ply);
        int rc1 = game_step_action(&h->games[i], ply1_actions[oi], h->max_ply);
        assert(rc1 == 0);
        int rc2 = game_step_action(&h->games[i], ply2_actions[oi], h->max_ply);
        assert(rc2 == 0);
    }
}

void ch_batch_observe(BatchHandle *h, float *obs_nhwc, uint8_t *legal_mask,
                      int8_t *stm_out, uint8_t *status_out) {
    const size_t obs_stride = 64 * 19;
    memset(obs_nhwc, 0, (size_t)h->n * obs_stride * sizeof(float));
    memset(legal_mask, 0, (size_t)h->n * NUM_ACTIONS * sizeof(uint8_t));

    for (int i = 0; i < h->n; i++) {
        const GameState *g = &h->games[i];
        int us = g->board.stm;
        int them = us ^ 1;
        float *ob = obs_nhwc + (size_t)i * obs_stride;

        float own_k = (us == WHITE) ? (float)((g->board.castling & 1) != 0) : (float)((g->board.castling & 4) != 0);
        float own_q = (us == WHITE) ? (float)((g->board.castling & 2) != 0) : (float)((g->board.castling & 8) != 0);
        float opp_k = (us == WHITE) ? (float)((g->board.castling & 4) != 0) : (float)((g->board.castling & 1) != 0);
        float opp_q = (us == WHITE) ? (float)((g->board.castling & 8) != 0) : (float)((g->board.castling & 2) != 0);
        float hm = (float)g->halfmove / 100.0f;
        float pl = (float)g->ply / (float)h->max_ply;

        for (int csq = 0; csq < NUM_SQUARES; csq++) {
            float *cell = ob + (size_t)csq * 19;
            cell[12] = own_k;
            cell[13] = own_q;
            cell[14] = opp_k;
            cell[15] = opp_q;
            cell[17] = hm;
            cell[18] = pl;
        }

        if (g->board.ep_sq >= 0) {
            int cep = (us == WHITE) ? g->board.ep_sq : flip_sq(g->board.ep_sq);
            ob[(size_t)cep * 19 + 16] = 1.0f;
        }

        for (int p = 0; p < 6; p++) {
            uint64_t own_bb = g->board.bb[us][p];
            while (own_bb) {
                int sq = __builtin_ctzll(own_bb);
                own_bb &= own_bb - 1;
                int csq = (us == WHITE) ? sq : flip_sq(sq);
                ob[(size_t)csq * 19 + p] = 1.0f;
            }
            uint64_t opp_bb = g->board.bb[them][p];
            while (opp_bb) {
                int sq = __builtin_ctzll(opp_bb);
                opp_bb &= opp_bb - 1;
                int csq = (us == WHITE) ? sq : flip_sq(sq);
                ob[(size_t)csq * 19 + 6 + p] = 1.0f;
            }
        }

        uint8_t *lm = legal_mask + (size_t)i * NUM_ACTIONS;
        if (g->status == STATUS_ONGOING) {
            for (int m = 0; m < g->num_legal; m++) {
                int act = move_to_action(g->legal_moves[m], us);
                lm[act] = 1;
            }
        }

        if (stm_out) stm_out[i] = (int8_t)us;
        if (status_out) status_out[i] = g->status;
    }
}

int ch_batch_step(BatchHandle *h, const int32_t *actions, float *rewards_stm,
                  uint8_t *done_out, uint8_t *status_out) {
    for (int i = 0; i < h->n; i++) {
        GameState *g = &h->games[i];
        if (g->status != STATUS_ONGOING) {
            rewards_stm[i] = 0.0f;
            done_out[i] = 1;
            status_out[i] = g->status;
            continue;
        }
        int mover = g->board.stm;
        int rc = game_step_action(g, actions[i], h->max_ply);
        if (rc != 0) {
            return -(i + 1);
        }
        if (g->status == STATUS_WHITE_WIN) {
            rewards_stm[i] = (mover == WHITE) ? 1.0f : -1.0f;
        } else if (g->status == STATUS_BLACK_WIN) {
            rewards_stm[i] = (mover == BLACK) ? 1.0f : -1.0f;
        } else {
            rewards_stm[i] = 0.0f;
        }
        done_out[i] = (g->status != STATUS_ONGOING) ? 1 : 0;
        status_out[i] = g->status;
    }
    return 0;
}

int ch_batch_get_fen(BatchHandle *h, int idx, char *buf, int buf_len) {
    assert(idx >= 0 && idx < h->n && buf_len >= 100);
    const GameState *g = &h->games[idx];
    const Board *b = &g->board;
    static const char PCHAR[2][6] = {
        {'P', 'N', 'B', 'R', 'Q', 'K'},
        {'p', 'n', 'b', 'r', 'q', 'k'}
    };
    int pos = 0;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            int sq = r * 8 + f;
            char ch = 0;
            for (int c = 0; c < 2 && !ch; c++) {
                int p = find_piece_at(b, c, sq);
                if (p != NO_PIECE) ch = PCHAR[c][p];
            }
            if (!ch) {
                empty++;
            } else {
                if (empty > 0) {
                    buf[pos++] = (char)('0' + empty);
                    empty = 0;
                }
                buf[pos++] = ch;
            }
        }
        if (empty > 0) buf[pos++] = (char)('0' + empty);
        if (r > 0) buf[pos++] = '/';
    }

    char cast[5];
    int cp = 0;
    if (b->castling & 1) cast[cp++] = 'K';
    if (b->castling & 2) cast[cp++] = 'Q';
    if (b->castling & 4) cast[cp++] = 'k';
    if (b->castling & 8) cast[cp++] = 'q';
    if (cp == 0) cast[cp++] = '-';
    cast[cp] = '\0';

    char ep[4];
    if (b->ep_sq >= 0) {
        ep[0] = (char)('a' + (b->ep_sq & 7));
        ep[1] = (char)('1' + (b->ep_sq >> 3));
        ep[2] = '\0';
    } else {
        ep[0] = '-';
        ep[1] = '\0';
    }

    int fullmove = (g->ply / 2) + 1;
    int tail = snprintf(buf + pos, (size_t)(buf_len - pos), " %c %s %s %d %d",
                        b->stm == WHITE ? 'w' : 'b', cast, ep, g->halfmove, fullmove);
    if (tail < 0 || pos + tail >= buf_len) return -1;
    return pos + tail;
}

int ch_batch_uci_to_action(BatchHandle *h, int idx, const char *uci) {
    assert(idx >= 0 && idx < h->n && uci != NULL);
    const GameState *g = &h->games[idx];
    size_t len = strlen(uci);
    if (len < 4 || len > 5) return -1;
    if (uci[0] < 'a' || uci[0] > 'h' || uci[1] < '1' || uci[1] > '8' ||
        uci[2] < 'a' || uci[2] > 'h' || uci[3] < '1' || uci[3] > '8') {
        return -1;
    }
    int from = (uci[1] - '1') * 8 + (uci[0] - 'a');
    int to = (uci[3] - '1') * 8 + (uci[2] - 'a');
    int promo = 0;
    if (len == 5) {
        char pc = uci[4];
        if (pc == 'q' || pc == 'Q') promo = QUEEN;
        else if (pc == 'r' || pc == 'R') promo = ROOK;
        else if (pc == 'b' || pc == 'B') promo = BISHOP;
        else if (pc == 'n' || pc == 'N') promo = KNIGHT;
        else return -1;
    }
    for (int i = 0; i < g->num_legal; i++) {
        Move m = g->legal_moves[i];
        if (m.from == from && m.to == to && m.promo == promo) {
            return move_to_action(m, g->board.stm);
        }
    }
    return -1;
}

int ch_batch_action_to_uci(BatchHandle *h, int idx, int32_t action, char *buf, int buf_len) {
    assert(idx >= 0 && idx < h->n && buf_len >= 6);
    const GameState *g = &h->games[idx];
    static const char PROMO_CH[6] = {'\0', 'n', 'b', 'r', 'q', '\0'};
    for (int i = 0; i < g->num_legal; i++) {
        Move m = g->legal_moves[i];
        if (move_to_action(m, g->board.stm) == action) {
            buf[0] = (char)('a' + (m.from & 7));
            buf[1] = (char)('1' + (m.from >> 3));
            buf[2] = (char)('a' + (m.to & 7));
            buf[3] = (char)('1' + (m.to >> 3));
            if (m.promo != 0) {
                buf[4] = PROMO_CH[m.promo];
                buf[5] = '\0';
                return 5;
            }
            buf[4] = '\0';
            return 4;
        }
    }
    return -1;
}

void ch_batch_random_actions(BatchHandle *h, int32_t *actions_out) {
    for (int i = 0; i < h->n; i++) {
        const GameState *g = &h->games[i];
        if (g->status != STATUS_ONGOING || g->num_legal == 0) {
            actions_out[i] = 0;
            continue;
        }
        uint64_t r = splitmix64(&h->rng);
        int idx = (int)(r % (uint64_t)g->num_legal);
        actions_out[i] = move_to_action(g->legal_moves[idx], g->board.stm);
    }
}

static const int PIECE_CP[6] = {100, 320, 330, 500, 900, 0};

static const int PST[6][64] = {
    /* PAWN */
    {
         0,  0,  0,  0,  0,  0,  0,  0,
         5, 10, 10,-20,-20, 10, 10,  5,
         5, -5,-10,  0,  0,-10, -5,  5,
         0,  0,  0, 20, 20,  0,  0,  0,
         5,  5, 10, 25, 25, 10,  5,  5,
        10, 10, 20, 30, 30, 20, 10, 10,
        50, 50, 50, 50, 50, 50, 50, 50,
         0,  0,  0,  0,  0,  0,  0,  0
    },
    /* KNIGHT */
    {
        -50,-40,-30,-30,-30,-30,-40,-50,
        -40,-20,  0,  5,  5,  0,-20,-40,
        -30,  5, 10, 15, 15, 10,  5,-30,
        -30,  0, 15, 20, 20, 15,  0,-30,
        -30,  5, 15, 20, 20, 15,  5,-30,
        -30,  0, 10, 15, 15, 10,  0,-30,
        -40,-20,  0,  0,  0,  0,-20,-40,
        -50,-40,-30,-30,-30,-30,-40,-50
    },
    /* BISHOP */
    {
        -20,-10,-10,-10,-10,-10,-10,-20,
        -10,  5,  0,  0,  0,  0,  5,-10,
        -10, 10, 10, 10, 10, 10, 10,-10,
        -10,  0, 10, 10, 10, 10,  0,-10,
        -10,  5,  5, 10, 10,  5,  5,-10,
        -10,  0,  5, 10, 10,  5,  0,-10,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -20,-10,-10,-10,-10,-10,-10,-20
    },
    /* ROOK */
    {
         0,  0,  0,  5,  5,  0,  0,  0,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
         5, 10, 10, 10, 10, 10, 10,  5,
         0,  0,  0,  0,  0,  0,  0,  0
    },
    /* QUEEN */
    {
        -20,-10,-10, -5, -5,-10,-10,-20,
        -10,  0,  5,  0,  0,  0,  0,-10,
        -10,  5,  5,  5,  5,  5,  0,-10,
          0,  0,  5,  5,  5,  5,  0, -5,
         -5,  0,  5,  5,  5,  5,  0, -5,
        -10,  0,  5,  5,  5,  5,  0,-10,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -20,-10,-10, -5, -5,-10,-10,-20
    },
    /* KING */
    {
         20, 30, 10,  0,  0, 10, 30, 20,
         20, 20,  0,  0,  0,  0, 20, 20,
        -10,-20,-20,-20,-20,-20,-20,-10,
        -20,-30,-30,-40,-40,-30,-30,-20,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30
    }
};

static int eval_board_cp_perspective(const Board *b, int perspective) {
    int opp = perspective ^ 1;
    int score = 0;

    for (int p = 0; p < 6; p++) {
        uint64_t mine = b->bb[perspective][p];
        int cnt = __builtin_popcountll(mine);
        score += PIECE_CP[p] * cnt;
        if (p == BISHOP && cnt >= 2) score += 25;
        while (mine) {
            int sq = __builtin_ctzll(mine);
            mine &= mine - 1;
            int csq = (perspective == WHITE) ? sq : flip_sq(sq);
            score += PST[p][csq];
        }

        uint64_t theirs = b->bb[opp][p];
        int ocnt = __builtin_popcountll(theirs);
        score -= PIECE_CP[p] * ocnt;
        if (p == BISHOP && ocnt >= 2) score -= 25;
        while (theirs) {
            int sq = __builtin_ctzll(theirs);
            theirs &= theirs - 1;
            int csq = (opp == WHITE) ? sq : flip_sq(sq);
            score -= PST[p][csq];
        }
    }
    return score;
}

static inline int eval_board_cp(const Board *b) {
    return eval_board_cp_perspective(b, b->stm);
}

void ch_batch_greedy_actions(BatchHandle *h, int32_t *actions_out) {
    Move opp_moves[MAX_LEGAL_MOVES];
    for (int i = 0; i < h->n; i++) {
        const GameState *g = &h->games[i];
        if (g->status != STATUS_ONGOING || g->num_legal == 0) {
            actions_out[i] = 0;
            continue;
        }
        int us = g->board.stm;
        float best_score = -1e18f;
        int best_idx = 0;
        for (int m = 0; m < g->num_legal; m++) {
            Board next = g->board;
            apply_board_move(&next, g->legal_moves[m], NULL, NULL);
            float mat = (float)eval_board_cp_perspective(&next, us);
            int opp_legal = gen_legal_moves(&next, opp_moves);
            float score;
            if (opp_legal == 0) {
                if (in_check(&next, next.stm)) {
                    score = 1000000.0f;
                } else {
                    score = (mat > 50.0f) ? -5000.0f : 500.0f;
                }
            } else {
                score = mat;
            }
            float jitter = (float)(splitmix64(&h->rng) & 0xFFFFULL) / 131072.0f;
            score += jitter;
            if (score > best_score) {
                best_score = score;
                best_idx = m;
            }
        }
        actions_out[i] = move_to_action(g->legal_moves[best_idx], us);
    }
}

#define AB_INF 32000
#define AB_MATE 30000
#define AB_MATE_BOUND 29000
#define MAX_SEARCH_DEPTH 16
#define MAX_QPLY 8
#define MAX_SEARCH_PATH (MAX_HIST + MAX_SEARCH_DEPTH + 4)
#define TT_SIZE 4096
#define TT_MASK (TT_SIZE - 1)

enum { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

typedef struct {
    uint64_t key;
    int16_t score;
    int8_t depth;
    uint8_t flag;
    Move best;
} TTEntry;

typedef struct {
    uint64_t nodes;
    uint64_t max_nodes;
    int aborted;
    uint64_t path_hashes[MAX_SEARCH_PATH];
    int path_len;
    TTEntry tt[TT_SIZE];
} SearchCtx;

static inline int same_move(Move a, Move b) {
    return a.from == b.from && a.to == b.to && a.promo == b.promo && a.flags == b.flags;
}

static int score_move(const Board *b, Move m) {
    const uint64_t center4 = (1ULL << 27) | (1ULL << 28) | (1ULL << 35) | (1ULL << 36);
    int us = b->stm;
    int them = us ^ 1;
    int score = 0;

    if (m.promo == QUEEN) score += 8000;
    else if (m.promo != 0) score += 4000;

    if (m.flags == MV_EP) {
        score += 1000 + 10 * PIECE_CP[PAWN] - PIECE_CP[PAWN];
    } else if (b->occ[them] & (1ULL << m.to)) {
        int victim = find_piece_at(b, them, m.to);
        int attacker = find_piece_at(b, us, m.from);
        score += 1000 + 10 * PIECE_CP[victim] - PIECE_CP[attacker];
    } else if (center4 & (1ULL << m.to)) {
        score += 10;
    }
    return score;
}

static inline void pick_best_move(Move *moves, int *scores, int n, int start) {
    int best_i = start;
    int best_s = scores[start];
    for (int i = start + 1; i < n; i++) {
        if (scores[i] > best_s) {
            best_s = scores[i];
            best_i = i;
        }
    }
    if (best_i != start) {
        Move tm = moves[start];
        moves[start] = moves[best_i];
        moves[best_i] = tm;
        int ts = scores[start];
        scores[start] = scores[best_i];
        scores[best_i] = ts;
    }
}

static inline int is_search_repetition(const SearchCtx *ctx, uint64_t hash) {
    for (int i = ctx->path_len - 2; i >= 0; i -= 2) {
        if (ctx->path_hashes[i] == hash) return 1;
    }
    return 0;
}

static int qsearch(const Board *b, int alpha, int beta, int ply, int qply, SearchCtx *ctx) {
    ctx->nodes++;
    if (ctx->max_nodes > 0 && ctx->nodes >= ctx->max_nodes) {
        ctx->aborted = 1;
        return 0;
    }
    if (qply >= MAX_QPLY) {
        return eval_board_cp(b);
    }

    int us = b->stm;
    int them = us ^ 1;
    int check = in_check(b, us);
    if (!check) {
        int stand_pat = eval_board_cp(b);
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;
    }

    Move all_moves[MAX_LEGAL_MOVES];
    int n_all = gen_legal_moves(b, all_moves);
    if (n_all == 0) {
        return check ? (-AB_MATE + ply) : 0;
    }

    Move cands[MAX_LEGAL_MOVES];
    int scores[MAX_LEGAL_MOVES];
    int n_cand = 0;
    for (int i = 0; i < n_all; i++) {
        Move m = all_moves[i];
        if (check || (b->occ[them] & (1ULL << m.to)) || m.flags == MV_EP || m.promo == QUEEN) {
            cands[n_cand] = m;
            scores[n_cand] = score_move(b, m);
            n_cand++;
        }
    }

    for (int i = 0; i < n_cand; i++) {
        pick_best_move(cands, scores, n_cand, i);
        Board next = *b;
        apply_board_move(&next, cands[i], NULL, NULL);
        int sc = -qsearch(&next, -beta, -alpha, ply + 1, qply + 1, ctx);
        if (ctx->aborted) return 0;
        if (sc >= beta) return beta;
        if (sc > alpha) alpha = sc;
    }
    return alpha;
}

static int negamax(const Board *b, int depth, int alpha, int beta, int ply, SearchCtx *ctx) {
    ctx->nodes++;
    if (ctx->max_nodes > 0 && ctx->nodes >= ctx->max_nodes) {
        ctx->aborted = 1;
        return 0;
    }
    if (ply > 0 && is_insufficient_material(b)) {
        return 0;
    }
    if (depth <= 0) {
        return qsearch(b, alpha, beta, ply, 0, ctx);
    }

    int orig_alpha = alpha;
    uint64_t key = ctx->path_hashes[ctx->path_len - 1];
    TTEntry *tte = &ctx->tt[key & TT_MASK];
    Move tt_move = {0, 0, 0, 0};
    int has_tt_move = 0;

    if (tte->flag != TT_NONE && tte->key == key) {
        tt_move = tte->best;
        has_tt_move = 1;
        if (tte->depth >= depth) {
            int tt_sc = (int)tte->score;
            if (tt_sc >= AB_MATE_BOUND) tt_sc -= ply;
            else if (tt_sc <= -AB_MATE_BOUND) tt_sc += ply;
            if (tte->flag == TT_EXACT) return tt_sc;
            if (tte->flag == TT_LOWER && tt_sc >= beta) return tt_sc;
            if (tte->flag == TT_UPPER && tt_sc <= alpha) return tt_sc;
        }
    }

    Move moves[MAX_LEGAL_MOVES];
    int n = gen_legal_moves(b, moves);
    if (n == 0) {
        return in_check(b, b->stm) ? (-AB_MATE + ply) : 0;
    }

    int scores[MAX_LEGAL_MOVES];
    for (int i = 0; i < n; i++) {
        if (has_tt_move && same_move(moves[i], tt_move)) {
            scores[i] = 1000000;
        } else {
            scores[i] = score_move(b, moves[i]);
        }
    }

    int best = -AB_INF;
    Move best_mv = moves[0];
    for (int i = 0; i < n; i++) {
        pick_best_move(moves, scores, n, i);
        Board next = *b;
        apply_board_move(&next, moves[i], NULL, NULL);
        uint64_t nh = compute_zobrist(&next);
        int sc;
        if (is_search_repetition(ctx, nh)) {
            sc = 0;
        } else {
            assert(ctx->path_len < MAX_SEARCH_PATH);
            ctx->path_hashes[ctx->path_len++] = nh;
            sc = -negamax(&next, depth - 1, -beta, -alpha, ply + 1, ctx);
            ctx->path_len--;
        }
        if (ctx->aborted) return 0;
        if (sc > best) {
            best = sc;
            best_mv = moves[i];
        }
        if (sc > alpha) alpha = sc;
        if (alpha >= beta) break;
    }

    int store_sc = best;
    if (store_sc >= AB_MATE_BOUND) store_sc += ply;
    else if (store_sc <= -AB_MATE_BOUND) store_sc -= ply;
    tte->key = key;
    tte->score = (int16_t)store_sc;
    tte->depth = (int8_t)depth;
    tte->flag = (uint8_t)((best <= orig_alpha) ? TT_UPPER : ((best >= beta) ? TT_LOWER : TT_EXACT));
    tte->best = best_mv;

    return best;
}

static int32_t ab_solve_game(const GameState *g, int target_depth, int max_nodes,
                             uint64_t seed, SearchCtx *ctx) {
    if (g->num_legal == 1) {
        return move_to_action(g->legal_moves[0], g->board.stm);
    }

    int n = g->num_legal;
    Move root_moves[MAX_LEGAL_MOVES];
    for (int m = 0; m < n; m++) {
        root_moves[m] = g->legal_moves[m];
    }
    for (int m = n - 1; m > 0; m--) {
        int j = (int)(splitmix64(&seed) % (uint64_t)(m + 1));
        Move tmp = root_moves[m];
        root_moves[m] = root_moves[j];
        root_moves[j] = tmp;
    }

    ctx->nodes = 0;
    ctx->max_nodes = (uint64_t)max_nodes;
    ctx->aborted = 0;
    memset(ctx->tt, 0, sizeof(ctx->tt));
    assert(g->hist_len <= MAX_HIST);
    memcpy(ctx->path_hashes, g->hash_history, (size_t)g->hist_len * sizeof(uint64_t));

    Move best_move = root_moves[0];
    int start_depth = (max_nodes > 0) ? 1 : target_depth;

    for (int d = start_depth; d <= target_depth; d++) {
        ctx->path_len = g->hist_len;
        int root_scores[MAX_LEGAL_MOVES];
        for (int m = 0; m < n; m++) {
            if (same_move(root_moves[m], best_move)) {
                root_scores[m] = 1000000;
            } else {
                root_scores[m] = score_move(&g->board, root_moves[m]);
            }
        }

        int alpha = -AB_INF;
        int beta = AB_INF;
        int iter_best_score = -AB_INF;
        Move iter_best_move = root_moves[0];
        int searched_any = 0;

        for (int m = 0; m < n; m++) {
            pick_best_move(root_moves, root_scores, n, m);
            Board next = g->board;
            apply_board_move(&next, root_moves[m], NULL, NULL);
            uint64_t nh = compute_zobrist(&next);
            int sc;
            if (is_search_repetition(ctx, nh)) {
                sc = 0;
            } else {
                assert(ctx->path_len < MAX_SEARCH_PATH);
                ctx->path_hashes[ctx->path_len++] = nh;
                sc = -negamax(&next, d - 1, -beta, -alpha, 1, ctx);
                ctx->path_len--;
            }
            if (ctx->aborted) break;
            searched_any = 1;
            if (sc > iter_best_score) {
                iter_best_score = sc;
                iter_best_move = root_moves[m];
            }
            if (sc > alpha) {
                alpha = sc;
            }
        }

        if (!ctx->aborted) {
            best_move = iter_best_move;
        } else {
            if (d == start_depth && searched_any) {
                best_move = iter_best_move;
            }
            break;
        }

        if (iter_best_score >= AB_MATE_BOUND) {
            break;
        }
    }

    return move_to_action(best_move, g->board.stm);
}

typedef struct {
    const BatchHandle *h;
    const int *active_idx;
    int active_count;
    int next_pos;
    pthread_mutex_t lock;
    int target_depth;
    int max_nodes;
    const uint64_t *seeds;
    int32_t *actions_out;
} ABWorkPool;

static void* ab_worker_fn(void *arg) {
    ABWorkPool *pool = (ABWorkPool*)arg;
    SearchCtx *ctx = (SearchCtx*)malloc(sizeof(SearchCtx));
    assert(ctx != NULL);

    while (1) {
        pthread_mutex_lock(&pool->lock);
        int pos = pool->next_pos++;
        pthread_mutex_unlock(&pool->lock);
        if (pos >= pool->active_count) break;
        int idx = pool->active_idx[pos];
        pool->actions_out[idx] = ab_solve_game(
            &pool->h->games[idx],
            pool->target_depth,
            pool->max_nodes,
            pool->seeds[idx],
            ctx
        );
    }

    free(ctx);
    return NULL;
}

void ch_batch_ab_actions(BatchHandle *h, int depth, int max_nodes, int num_threads,
                         const uint8_t *mask, int32_t *actions_out) {
    assert(depth >= 0 && max_nodes >= 0 && (depth >= 1 || max_nodes > 0));
    int target_depth = (max_nodes == 0) ? depth : (depth > 0 ? depth : MAX_SEARCH_DEPTH);
    if (target_depth > MAX_SEARCH_DEPTH) target_depth = MAX_SEARCH_DEPTH;

    int *active_idx = (int*)malloc((size_t)h->n * sizeof(int));
    uint64_t *seeds = (uint64_t*)malloc((size_t)h->n * sizeof(uint64_t));
    assert(active_idx != NULL && seeds != NULL);

    int active_count = 0;
    for (int i = 0; i < h->n; i++) {
        const GameState *g = &h->games[i];
        if ((mask != NULL && mask[i] == 0) || g->status != STATUS_ONGOING || g->num_legal == 0) {
            actions_out[i] = 0;
        } else {
            seeds[i] = splitmix64(&h->rng);
            active_idx[active_count++] = i;
        }
    }

    int eff_threads = num_threads;
    if (eff_threads <= 0) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        eff_threads = (ncpu > 1) ? (int)ncpu : 1;
        if (eff_threads > 8) eff_threads = 8;
    }
    if (eff_threads > active_count) eff_threads = active_count;

    if (active_count < 4 || eff_threads <= 1) {
        SearchCtx *ctx = (SearchCtx*)malloc(sizeof(SearchCtx));
        assert(ctx != NULL);
        for (int k = 0; k < active_count; k++) {
            int idx = active_idx[k];
            actions_out[idx] = ab_solve_game(
                &h->games[idx], target_depth, max_nodes, seeds[idx], ctx
            );
        }
        free(ctx);
    } else {
        ABWorkPool pool;
        pool.h = h;
        pool.active_idx = active_idx;
        pool.active_count = active_count;
        pool.next_pos = 0;
        pthread_mutex_init(&pool.lock, NULL);
        pool.target_depth = target_depth;
        pool.max_nodes = max_nodes;
        pool.seeds = seeds;
        pool.actions_out = actions_out;

        pthread_t threads[16];
        if (eff_threads > 16) eff_threads = 16;
        for (int t = 0; t < eff_threads; t++) {
            int rc = pthread_create(&threads[t], NULL, ab_worker_fn, &pool);
            assert(rc == 0);
        }
        for (int t = 0; t < eff_threads; t++) {
            pthread_join(threads[t], NULL);
        }
        pthread_mutex_destroy(&pool.lock);
    }

    free(seeds);
    free(active_idx);
}

int ch_generate_2ply_openings(int max_openings, int32_t *ply1_out, int32_t *ply2_out) {
    ch_init_tables();
    Board root;
    board_startpos(&root);
    Move m1[MAX_LEGAL_MOVES];
    int n1 = gen_legal_moves(&root, m1);
    int k = 0;
    for (int i = 0; i < n1; i++) {
        Board b1 = root;
        apply_board_move(&b1, m1[i], NULL, NULL);
        Move m2[MAX_LEGAL_MOVES];
        int n2 = gen_legal_moves(&b1, m2);
        for (int j = 0; j < n2; j++) {
            if (k < max_openings) {
                ply1_out[k] = move_to_action(m1[i], WHITE);
                ply2_out[k] = move_to_action(m2[j], BLACK);
            }
            k++;
        }
    }
    return k;
}
