#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>

#define NUM_SQUARES 36
#define BOARD_MASK ((1ULL << 36) - 1ULL)
#define NUM_ACTIONS 1332
#define MAX_LEGAL_MOVES 256
#define MAX_HIST 520

enum Color { WHITE = 0, BLACK = 1 };
enum Piece { PAWN = 0, KNIGHT = 1, ROOK = 2, QUEEN = 3, KING = 4, NO_PIECE = 5 };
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

/* Directions: 0:N(+6), 1:S(-6), 2:E(+1), 3:W(-1), 4:NE(+7), 5:NW(+5), 6:SE(-5), 7:SW(-7) */
static uint64_t KNIGHT_ATT[NUM_SQUARES];
static uint64_t KING_ATT[NUM_SQUARES];
static uint64_t PAWN_ATT[2][NUM_SQUARES];
static uint64_t RAY_MASK[8][NUM_SQUARES];
static uint64_t ZOBRIST_PIECE[2][5][NUM_SQUARES];
static uint64_t ZOBRIST_STM;
static int TABLES_READY = 0;

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline int flip_sq(int sq) {
    int r = sq / 6;
    int f = sq % 6;
    return (5 - r) * 6 + f;
}

void la_init_tables(void) {
    if (TABLES_READY) return;

    const int dr[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int df[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const int kdr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
    const int kdf[8] = {1, -1, 2, -2, 2, -2, 1, -1};

    for (int sq = 0; sq < NUM_SQUARES; sq++) {
        int r = sq / 6;
        int f = sq % 6;

        uint64_t kn = 0, ki = 0;
        for (int i = 0; i < 8; i++) {
            int nr = r + kdr[i], nf = f + kdf[i];
            if (nr >= 0 && nr < 6 && nf >= 0 && nf < 6) {
                kn |= (1ULL << (nr * 6 + nf));
            }
            int kr = r + dr[i], kf = f + df[i];
            if (kr >= 0 && kr < 6 && kf >= 0 && kf < 6) {
                ki |= (1ULL << (kr * 6 + kf));
            }
        }
        KNIGHT_ATT[sq] = kn;
        KING_ATT[sq] = ki;

        uint64_t wp = 0, bp = 0;
        if (r + 1 < 6) {
            if (f - 1 >= 0) wp |= (1ULL << ((r + 1) * 6 + (f - 1)));
            if (f + 1 < 6)  wp |= (1ULL << ((r + 1) * 6 + (f + 1)));
        }
        if (r - 1 >= 0) {
            if (f - 1 >= 0) bp |= (1ULL << ((r - 1) * 6 + (f - 1)));
            if (f + 1 < 6)  bp |= (1ULL << ((r - 1) * 6 + (f + 1)));
        }
        PAWN_ATT[WHITE][sq] = wp;
        PAWN_ATT[BLACK][sq] = bp;

        for (int d = 0; d < 8; d++) {
            uint64_t ray = 0;
            int cr = r + dr[d], cf = f + df[d];
            while (cr >= 0 && cr < 6 && cf >= 0 && cf < 6) {
                ray |= (1ULL << (cr * 6 + cf));
                cr += dr[d];
                cf += df[d];
            }
            RAY_MASK[d][sq] = ray;
        }
    }

    uint64_t zseed = 0x51a05a1a05ULL;
    for (int c = 0; c < 2; c++) {
        for (int p = 0; p < 5; p++) {
            for (int sq = 0; sq < NUM_SQUARES; sq++) {
                ZOBRIST_PIECE[c][p][sq] = splitmix64(&zseed);
            }
        }
    }
    ZOBRIST_STM = splitmix64(&zseed);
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
    uint64_t bb[2][5];
    uint64_t occ[2];
    int stm;
} Board;

static inline void board_recompute_occ(Board *b) {
    for (int c = 0; c < 2; c++) {
        b->occ[c] = b->bb[c][0] | b->bb[c][1] | b->bb[c][2] | b->bb[c][3] | b->bb[c][4];
    }
}

static void board_startpos(Board *b) {
    memset(b, 0, sizeof(*b));
    /* Rank 0: RNQKNR, Rank 1: PPPPPP */
    b->bb[WHITE][ROOK]   = (1ULL << 0) | (1ULL << 5);
    b->bb[WHITE][KNIGHT] = (1ULL << 1) | (1ULL << 4);
    b->bb[WHITE][QUEEN]  = (1ULL << 2);
    b->bb[WHITE][KING]   = (1ULL << 3);
    b->bb[WHITE][PAWN]   = 0x3FULL << 6;

    /* Rank 5: rnqknr, Rank 4: pppppp */
    b->bb[BLACK][ROOK]   = (1ULL << 30) | (1ULL << 35);
    b->bb[BLACK][KNIGHT] = (1ULL << 31) | (1ULL << 34);
    b->bb[BLACK][QUEEN]  = (1ULL << 32);
    b->bb[BLACK][KING]   = (1ULL << 33);
    b->bb[BLACK][PAWN]   = 0x3FULL << 24;

    board_recompute_occ(b);
    b->stm = WHITE;
}

static int board_from_fen(Board *b, const char *fen) {
    memset(b, 0, sizeof(*b));
    int r = 5, f = 0;
    const char *p = fen;
    while (*p && *p != ' ') {
        if (*p == '/') {
            if (f != 6 || r <= 0) return -1;
            r--;
            f = 0;
        } else if (*p >= '1' && *p <= '6') {
            f += (*p - '0');
            if (f > 6) return -1;
        } else {
            if (f >= 6) return -1;
            int sq = r * 6 + f;
            int c = (*p >= 'A' && *p <= 'Z') ? WHITE : BLACK;
            char ch = (*p >= 'A' && *p <= 'Z') ? *p : (*p - 'a' + 'A');
            int piece = NO_PIECE;
            if (ch == 'P') piece = PAWN;
            else if (ch == 'N') piece = KNIGHT;
            else if (ch == 'R') piece = ROOK;
            else if (ch == 'Q') piece = QUEEN;
            else if (ch == 'K') piece = KING;
            else return -1;
            b->bb[c][piece] |= (1ULL << sq);
            f++;
        }
        p++;
    }
    if (r != 0 || f != 6) return -1;
    while (*p == ' ') p++;
    if (*p == 'w') b->stm = WHITE;
    else if (*p == 'b') b->stm = BLACK;
    else return -1;
    board_recompute_occ(b);
    return 0;
}

static inline int is_square_attacked(const Board *b, int sq, int by_color) {
    uint64_t all_occ = b->occ[WHITE] | b->occ[BLACK];
    if (PAWN_ATT[by_color ^ 1][sq] & b->bb[by_color][PAWN]) return 1;
    if (KNIGHT_ATT[sq] & b->bb[by_color][KNIGHT]) return 1;
    if (KING_ATT[sq] & b->bb[by_color][KING]) return 1;
    if (ortho_attacks(sq, all_occ) & (b->bb[by_color][ROOK] | b->bb[by_color][QUEEN])) return 1;
    if (diag_attacks(sq, all_occ) & b->bb[by_color][QUEEN]) return 1;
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
    uint8_t promo; /* 0 or QUEEN/ROOK/KNIGHT */
} Move;

static inline int move_to_action(Move m, int stm) {
    int cf = (stm == WHITE) ? m.from : flip_sq(m.from);
    int ct = (stm == WHITE) ? m.to : flip_sq(m.to);
    if (m.promo == 0 || m.promo == QUEEN) {
        return cf * 36 + ct;
    }
    int cfile = cf % 6;
    int tfile = ct % 6;
    int df = tfile - cfile;
    assert(cf / 6 == 4 && ct / 6 == 5 && df >= -1 && df <= 1);
    int up_idx = (m.promo == ROOK) ? 0 : 1;
    return 1296 + (cfile * 3 + (df + 1)) * 2 + up_idx;
}

static inline int find_piece_at(const Board *b, int color, int sq) {
    uint64_t bit = 1ULL << sq;
    for (int p = 0; p < 5; p++) {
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
    if (b->occ[them] & to_bit) {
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
    b->stm = them;
}

static int gen_legal_moves(const Board *b, Move *out) {
    int us = b->stm;
    int them = us ^ 1;
    uint64_t our_occ = b->occ[us];
    uint64_t their_occ = b->occ[them];
    uint64_t all_occ = our_occ | their_occ;
    int count = 0;

    /* Helper macro to push if king safe after move */
    #define TRY_PUSH(FR, TO, PR) do { \
        Board tmp = *b; \
        Move mv = {(uint8_t)(FR), (uint8_t)(TO), (uint8_t)(PR)}; \
        apply_board_move(&tmp, mv, NULL, NULL); \
        if (!in_check(&tmp, us)) { \
            out[count++] = mv; \
        } \
    } while (0)

    /* Pawns */
    uint64_t pawns = b->bb[us][PAWN];
    int promo_rank = (us == WHITE) ? 5 : 0;
    int push_delta = (us == WHITE) ? 6 : -6;
    while (pawns) {
        int sq = __builtin_ctzll(pawns);
        pawns &= pawns - 1;
        int push_sq = sq + push_delta;
        if (push_sq >= 0 && push_sq < 36 && !(all_occ & (1ULL << push_sq))) {
            if (push_sq / 6 == promo_rank) {
                TRY_PUSH(sq, push_sq, QUEEN);
                TRY_PUSH(sq, push_sq, ROOK);
                TRY_PUSH(sq, push_sq, KNIGHT);
            } else {
                TRY_PUSH(sq, push_sq, 0);
            }
        }
        uint64_t caps = PAWN_ATT[us][sq] & their_occ;
        while (caps) {
            int to = __builtin_ctzll(caps);
            caps &= caps - 1;
            if (to / 6 == promo_rank) {
                TRY_PUSH(sq, to, QUEEN);
                TRY_PUSH(sq, to, ROOK);
                TRY_PUSH(sq, to, KNIGHT);
            } else {
                TRY_PUSH(sq, to, 0);
            }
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
            TRY_PUSH(sq, to, 0);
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
            TRY_PUSH(sq, to, 0);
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
            TRY_PUSH(sq, to, 0);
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
            TRY_PUSH(sq, to, 0);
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

uint64_t la_perft(int depth) {
    la_init_tables();
    Board b;
    board_startpos(&b);
    return perft_rec(&b, depth);
}

uint64_t la_perft_fen(const char *fen, int depth) {
    la_init_tables();
    Board b;
    if (board_from_fen(&b, fen) != 0) return UINT64_MAX;
    return perft_rec(&b, depth);
}

static inline uint64_t compute_zobrist(const Board *b) {
    uint64_t h = (b->stm == BLACK) ? ZOBRIST_STM : 0ULL;
    for (int c = 0; c < 2; c++) {
        for (int p = 0; p < 5; p++) {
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
    int total_knights = __builtin_popcountll(b->bb[WHITE][KNIGHT]) +
                        __builtin_popcountll(b->bb[BLACK][KNIGHT]);
    return total_knights <= 1;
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

BatchHandle* la_batch_create(int n, int max_ply, uint64_t seed) {
    la_init_tables();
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

void la_batch_destroy(BatchHandle *h) {
    if (!h) return;
    free(h->games);
    free(h);
}

void la_batch_reset(BatchHandle *h, const uint8_t *mask) {
    for (int i = 0; i < h->n; i++) {
        if (mask == NULL || mask[i] != 0) {
            game_reset(&h->games[i], h->max_ply);
        }
    }
}

void la_batch_reset_openings(BatchHandle *h, int num_openings,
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

void la_batch_observe(BatchHandle *h, float *obs_nhwc, uint8_t *legal_mask,
                      int8_t *stm_out, uint8_t *status_out) {
    const size_t obs_stride = 36 * 12;
    memset(obs_nhwc, 0, (size_t)h->n * obs_stride * sizeof(float));
    memset(legal_mask, 0, (size_t)h->n * NUM_ACTIONS * sizeof(uint8_t));

    for (int i = 0; i < h->n; i++) {
        const GameState *g = &h->games[i];
        int us = g->board.stm;
        int them = us ^ 1;
        float *ob = obs_nhwc + (size_t)i * obs_stride;

        float hm = (float)g->halfmove / 100.0f;
        float pl = (float)g->ply / (float)h->max_ply;
        for (int csq = 0; csq < NUM_SQUARES; csq++) {
            ob[csq * 12 + 10] = hm;
            ob[csq * 12 + 11] = pl;
        }

        for (int p = 0; p < 5; p++) {
            uint64_t own_bb = g->board.bb[us][p];
            while (own_bb) {
                int sq = __builtin_ctzll(own_bb);
                own_bb &= own_bb - 1;
                int csq = (us == WHITE) ? sq : flip_sq(sq);
                ob[csq * 12 + p] = 1.0f;
            }
            uint64_t opp_bb = g->board.bb[them][p];
            while (opp_bb) {
                int sq = __builtin_ctzll(opp_bb);
                opp_bb &= opp_bb - 1;
                int csq = (us == WHITE) ? sq : flip_sq(sq);
                ob[csq * 12 + 5 + p] = 1.0f;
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

int la_batch_step(BatchHandle *h, const int32_t *actions, float *rewards_stm,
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

void la_batch_random_actions(BatchHandle *h, int32_t *actions_out) {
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

static float eval_board_1ply(const Board *b, int perspective) {
    static const float PIECE_VAL[5] = {100.0f, 300.0f, 500.0f, 900.0f, 0.0f};
    int opp = perspective ^ 1;
    float score = 0.0f;
    for (int p = 0; p < 4; p++) {
        score += PIECE_VAL[p] * (float)__builtin_popcountll(b->bb[perspective][p]);
        score -= PIECE_VAL[p] * (float)__builtin_popcountll(b->bb[opp][p]);
    }
    /* Small positional bonuses: pawn advancement + center 4 squares */
    uint64_t mp = b->bb[perspective][PAWN];
    while (mp) {
        int sq = __builtin_ctzll(mp);
        mp &= mp - 1;
        int cr = (perspective == WHITE) ? (sq / 6) : (5 - (sq / 6));
        score += 3.0f * (float)cr;
    }
    uint64_t op = b->bb[opp][PAWN];
    while (op) {
        int sq = __builtin_ctzll(op);
        op &= op - 1;
        int cr = (opp == WHITE) ? (sq / 6) : (5 - (sq / 6));
        score -= 3.0f * (float)cr;
    }
    const uint64_t center4 = (1ULL << 14) | (1ULL << 15) | (1ULL << 20) | (1ULL << 21);
    score += 6.0f * (float)__builtin_popcountll(b->occ[perspective] & center4);
    score -= 6.0f * (float)__builtin_popcountll(b->occ[opp] & center4);
    return score;
}

void la_batch_greedy_actions(BatchHandle *h, int32_t *actions_out) {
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
            float mat = eval_board_1ply(&next, us);
            int opp_legal = gen_legal_moves(&next, opp_moves);
            float score;
            if (opp_legal == 0) {
                if (in_check(&next, next.stm)) {
                    score = 1000000.0f; /* immediate checkmate */
                } else {
                    score = (mat > 50.0f) ? -5000.0f : 500.0f; /* avoid stalemate if winning */
                }
            } else {
                score = mat;
            }
            /* Tiny tie-break jitter in [0, 0.5) */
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

#define AB_INF 1000000
#define AB_MATE 900000
#define MAX_SEARCH_DEPTH 16
#define MAX_QPLY 8
#define MAX_SEARCH_PATH (MAX_HIST + MAX_SEARCH_DEPTH + 4)

static const int PIECE_CP[5] = {100, 300, 500, 900, 0};

static int eval_board_cp(const Board *b) {
    static const int PAWN_RANK_BONUS[6] = {0, 0, 8, 18, 35, 0};
    const uint64_t center4 = (1ULL << 14) | (1ULL << 15) | (1ULL << 20) | (1ULL << 21);
    int us = b->stm;
    int them = us ^ 1;
    int score = 0;

    for (int p = 0; p < 4; p++) {
        score += PIECE_CP[p] * __builtin_popcountll(b->bb[us][p]);
        score -= PIECE_CP[p] * __builtin_popcountll(b->bb[them][p]);
    }

    uint64_t mp = b->bb[us][PAWN];
    while (mp) {
        int sq = __builtin_ctzll(mp);
        mp &= mp - 1;
        int cr = (us == WHITE) ? (sq / 6) : (5 - (sq / 6));
        score += PAWN_RANK_BONUS[cr];
    }
    uint64_t op = b->bb[them][PAWN];
    while (op) {
        int sq = __builtin_ctzll(op);
        op &= op - 1;
        int cr = (them == WHITE) ? (sq / 6) : (5 - (sq / 6));
        score -= PAWN_RANK_BONUS[cr];
    }

    uint64_t mn = b->bb[us][KNIGHT];
    while (mn) {
        int sq = __builtin_ctzll(mn);
        mn &= mn - 1;
        int r = sq / 6, f = sq % 6;
        if ((1ULL << sq) & center4) score += 14;
        else if (r == 0 || r == 5 || f == 0 || f == 5) score -= 10;
        else score += 4;
    }
    uint64_t on = b->bb[them][KNIGHT];
    while (on) {
        int sq = __builtin_ctzll(on);
        on &= on - 1;
        int r = sq / 6, f = sq % 6;
        if ((1ULL << sq) & center4) score -= 14;
        else if (r == 0 || r == 5 || f == 0 || f == 5) score += 10;
        else score -= 4;
    }

    uint64_t our_nonking = b->occ[us] ^ b->bb[us][KING];
    uint64_t their_nonking = b->occ[them] ^ b->bb[them][KING];
    score += 8 * __builtin_popcountll(our_nonking & center4);
    score -= 8 * __builtin_popcountll(their_nonking & center4);
    return score;
}

static int score_move(const Board *b, Move m) {
    const uint64_t center4 = (1ULL << 14) | (1ULL << 15) | (1ULL << 20) | (1ULL << 21);
    int us = b->stm;
    int them = us ^ 1;
    int score = 0;

    if (m.promo == QUEEN) score += 8000;
    else if (m.promo != 0) score += 4000;

    if (b->occ[them] & (1ULL << m.to)) {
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

typedef struct {
    uint64_t nodes;
    uint64_t max_nodes;
    int aborted;
    uint64_t path_hashes[MAX_SEARCH_PATH];
    int path_len;
} SearchCtx;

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
        if (check || (b->occ[them] & (1ULL << m.to)) || m.promo == QUEEN) {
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

    Move moves[MAX_LEGAL_MOVES];
    int n = gen_legal_moves(b, moves);
    if (n == 0) {
        return in_check(b, b->stm) ? (-AB_MATE + ply) : 0;
    }

    int scores[MAX_LEGAL_MOVES];
    for (int i = 0; i < n; i++) {
        scores[i] = score_move(b, moves[i]);
    }

    int best = -AB_INF;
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
        if (sc > best) best = sc;
        if (sc > alpha) alpha = sc;
        if (alpha >= beta) break;
    }
    return best;
}

void la_batch_ab_actions(BatchHandle *h, int depth, int max_nodes,
                         const uint8_t *mask, int32_t *actions_out) {
    assert(depth >= 0 && max_nodes >= 0 && (depth >= 1 || max_nodes > 0));
    int target_depth = (max_nodes == 0) ? depth : (depth > 0 ? depth : MAX_SEARCH_DEPTH);
    if (target_depth > MAX_SEARCH_DEPTH) target_depth = MAX_SEARCH_DEPTH;

    for (int i = 0; i < h->n; i++) {
        const GameState *g = &h->games[i];
        if ((mask != NULL && mask[i] == 0) || g->status != STATUS_ONGOING || g->num_legal == 0) {
            actions_out[i] = 0;
            continue;
        }
        if (g->num_legal == 1) {
            actions_out[i] = move_to_action(g->legal_moves[0], g->board.stm);
            continue;
        }

        int n = g->num_legal;
        Move root_moves[MAX_LEGAL_MOVES];
        for (int m = 0; m < n; m++) {
            root_moves[m] = g->legal_moves[m];
        }
        for (int m = n - 1; m > 0; m--) {
            int j = (int)(splitmix64(&h->rng) % (uint64_t)(m + 1));
            Move tmp = root_moves[m];
            root_moves[m] = root_moves[j];
            root_moves[j] = tmp;
        }

        SearchCtx ctx;
        ctx.nodes = 0;
        ctx.max_nodes = (uint64_t)max_nodes;
        ctx.aborted = 0;
        assert(g->hist_len <= MAX_HIST);
        memcpy(ctx.path_hashes, g->hash_history, (size_t)g->hist_len * sizeof(uint64_t));

        Move best_move = root_moves[0];
        int start_depth = (max_nodes > 0) ? 1 : target_depth;

        for (int d = start_depth; d <= target_depth; d++) {
            ctx.path_len = g->hist_len;
            int root_scores[MAX_LEGAL_MOVES];
            for (int m = 0; m < n; m++) {
                if (root_moves[m].from == best_move.from &&
                    root_moves[m].to == best_move.to &&
                    root_moves[m].promo == best_move.promo) {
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
                if (is_search_repetition(&ctx, nh)) {
                    sc = 0;
                } else {
                    assert(ctx.path_len < MAX_SEARCH_PATH);
                    ctx.path_hashes[ctx.path_len++] = nh;
                    sc = -negamax(&next, d - 1, -beta, -alpha, 1, &ctx);
                    ctx.path_len--;
                }
                if (ctx.aborted) break;
                searched_any = 1;
                if (sc > iter_best_score) {
                    iter_best_score = sc;
                    iter_best_move = root_moves[m];
                }
                if (sc > alpha) {
                    alpha = sc;
                }
            }

            if (!ctx.aborted) {
                best_move = iter_best_move;
            } else {
                if (d == start_depth && searched_any) {
                    best_move = iter_best_move;
                }
                break;
            }

            if (iter_best_score >= AB_MATE - 100) {
                break;
            }
        }

        actions_out[i] = move_to_action(best_move, g->board.stm);
    }
}

int la_generate_2ply_openings(int max_openings, int32_t *ply1_out, int32_t *ply2_out) {
    la_init_tables();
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
