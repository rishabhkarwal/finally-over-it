#pragma once

#include <Box2D/Common/b2Math.h>

#include <algorithm>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

// The sweep follows the SGI tessellator that Unity uses, since the order of the pieces has to match the game
// Copyright (C) 1991-2000 Silicon Graphics, Inc. All Rights Reserved. Licence: http://oss.sgi.com/projects/FreeB/

namespace goi {

namespace cut_detail {

constexpr int NONE = -1;
constexpr int MAX_CORNERS = 8;

// position along the sweep (s) and across it (t)
struct Corner {
    float s, t;
    int edge;
};

// half of an edge
struct Half {
    int corner;
    int around;
    int next;
    int face;
    int region = NONE;
};

struct Face {
    int edge;
    bool inside = false;
};

// the strip under one edge that crosses the sweep line
struct Region {
    int upper;
    int above = NONE, below = NONE;
    bool inside = false;
    // the upper edge only holds a place until the next corner in the strip
    bool placeholder = false;
};

// the two halves of an edge are 2k and 2k + 1
[[nodiscard]] constexpr int other(int half) {
    return half % 2 == 0 ? half + 1 : half - 1;
}

inline void require(bool ok) {
    if (!ok) {
        throw std::runtime_error("cut: the outline crosses itself or comes too close to itself");
    }
}

[[nodiscard]] inline bool before(const Corner &a, const Corner &b) {
    return a.s < b.s || (a.s == b.s && a.t <= b.t);
}

// height of b above the line from a to c, with a, b, c in sweep order
[[nodiscard]] inline float height(const Corner &a, const Corner &b, const Corner &c) {
    const float left = b.s - a.s;
    const float right = c.s - b.s;
    if (!(left + right > 0.0F)) {
        return 0.0F;
    }
    if (left < right) {
        return (b.t - a.t) + (a.t - c.t) * (left / (left + right));
    }
    return (b.t - c.t) + (c.t - a.t) * (right / (left + right));
}

[[nodiscard]] inline bool turns_left(const Corner &a, const Corner &b, const Corner &c) {
    return a.s * (b.t - c.t) + b.s * (c.t - a.t) + c.s * (a.t - b.t) >= 0.0F;
}

class Cutter {
  public:
    explicit Cutter(std::span<const b2Vec2> outline) : outline_(outline), size_(static_cast<int>(outline.size())) {
        if (size_ < 3) {
            throw std::runtime_error("cut: an outline needs at least 3 corners");
        }
        const int last = 2 * (size_ - 1);
        for (int i = 0; i < size_; ++i) {
            const int previous = i == 0 ? last : 2 * (i - 1);
            const int following = i == size_ - 1 ? 0 : 2 * (i + 1);
            corners_.push_back({outline[i].x, outline[i].y, i == 0 ? last + 1 : 2 * i});
            halves_.push_back({i, previous + 1, following, 0});
            halves_.push_back({following / 2, following, previous + 1, 1});
            edge_order_.push_back(last - 2 * i);
        }
        faces_ = {{0}, {1}};
        face_order_ = {1, 0};
        make_anticlockwise();
    }

    [[nodiscard]] std::vector<std::vector<b2Vec2>> run() {
        sweep();
        drop_two_sided_faces();
        for (const int face : std::vector<int>(face_order_)) {
            if (faces_[face].inside) {
                triangulate(face);
            }
        }
        merge();
        std::vector<std::vector<b2Vec2>> pieces;
        for (const int face : face_order_) {
            if (!faces_[face].inside) {
                continue;
            }
            auto &piece = pieces.emplace_back();
            for_loop(faces_[face].edge, [&](int e) { piece.push_back(outline_[halves_[e].corner]); });
        }
        return pieces;
    }

  private:
    std::span<const b2Vec2> outline_;
    int size_;
    std::vector<Corner> corners_;
    std::vector<Half> halves_;
    std::vector<Face> faces_;
    std::vector<Region> regions_;
    // the pieces come out in the order of these lists
    std::vector<int> edge_order_, face_order_;

    [[nodiscard]] const Corner &start(int e) const { return corners_[halves_[e].corner]; }
    [[nodiscard]] const Corner &end(int e) const { return start(other(e)); }
    [[nodiscard]] int next(int e) const { return halves_[e].next; }
    [[nodiscard]] int previous(int e) const { return other(halves_[e].around); }
    [[nodiscard]] int around(int e) const { return halves_[e].around; }
    [[nodiscard]] int around_back(int e) const { return halves_[other(e)].next; }

    template <class F> void for_loop(int first, F &&visit) const {
        int e = first;
        do {
            visit(e);
            e = next(e);
        } while (e != first);
    }

    void make_anticlockwise() {
        float area = 0.0F;
        for_loop(0, [&](int e) { area += (start(e).s - end(e).s) * (start(e).t + end(e).t); });
        if (area < 0.0F) {
            for (Corner &c : corners_) {
                c.t = -c.t;
            }
        }
    }

    // edits of the mesh

    void swap_around(int a, int b) {
        const int after_a = around(a);
        const int after_b = around(b);
        halves_[other(after_a)].next = b;
        halves_[other(after_b)].next = a;
        halves_[a].around = after_b;
        halves_[b].around = after_a;
    }

    void label(int edge, int face) {
        for_loop(edge, [&](int e) { halves_[e].face = face; });
    }

    void add_face(int edge, int old) {
        const int face = static_cast<int>(faces_.size());
        faces_.push_back({edge, faces_[old].inside});
        face_order_.insert(std::ranges::find(face_order_, old), face);
        label(edge, face);
    }

    void absorb_face(int face, int into) {
        label(faces_[face].edge, into);
        std::erase(face_order_, face);
    }

    // joins or parts two edges at their shared corner
    void splice(int a, int b) {
        const int face = halves_[a].face;
        const bool joins = halves_[b].face != face;
        if (joins) {
            absorb_face(halves_[b].face, face);
        }
        swap_around(b, a);
        if (!joins) {
            add_face(b, face);
            faces_[face].edge = a;
        }
    }

    // moves e round its corner to sit just before `after`
    void reattach(int e, int after) {
        const int back = around_back(e);
        splice(back, e);
        corners_[halves_[e].corner].edge = back;
        splice(around_back(after), e);
    }

    // a new edge from the end of a to the start of b
    int connect(int a, int b) {
        const int e = static_cast<int>(halves_.size());
        const int face = halves_[a].face;
        const bool joins = halves_[b].face != face;
        edge_order_.insert(std::ranges::find(edge_order_, a - a % 2), e);
        halves_.push_back({halves_[other(a)].corner, e, e + 1, face});
        halves_.push_back({halves_[b].corner, e + 1, e, face});
        if (joins) {
            absorb_face(halves_[b].face, face);
        }
        swap_around(e, next(a));
        swap_around(e + 1, b);
        faces_[face].edge = e + 1;
        if (!joins) {
            add_face(e, face);
        }
        return e;
    }

    void remove(int e) {
        const int face = halves_[other(e)].face;
        const bool joins = halves_[e].face != face;
        if (joins) {
            absorb_face(halves_[e].face, face);
        }
        faces_[face].edge = around_back(e);
        corners_[halves_[e].corner].edge = around(e);
        swap_around(e, around_back(e));
        if (!joins) {
            add_face(e, face);
        }
        faces_[halves_[e].face].edge = around_back(other(e));
        corners_[halves_[other(e)].corner].edge = around(other(e));
        swap_around(other(e), around_back(other(e)));
        std::erase(edge_order_, e - e % 2);
    }

    // the sweep, from left to right; the upper edge of a region runs from right to left

    [[nodiscard]] bool is_outline(int e) const { return e < 2 * size_; }

    // whether edge a is below edge b at corner v
    [[nodiscard]] bool is_below(int a, int b, int v) const {
        const Corner &here = corners_[v];
        const bool a_ends = halves_[other(a)].corner == v;
        const bool b_ends = halves_[other(b)].corner == v;
        if (a_ends && b_ends) {
            return before(start(a), start(b)) ? height(end(b), start(a), start(b)) <= 0.0F
                                              : height(end(a), start(b), start(a)) >= 0.0F;
        }
        if (a_ends) {
            return height(end(b), here, start(b)) <= 0.0F;
        }
        if (b_ends) {
            return height(end(a), here, start(a)) >= 0.0F;
        }
        return height(end(a), here, start(a)) >= height(end(b), here, start(b));
    }

    void add_region(int above, int upper, int v) {
        int below = regions_[above].below;
        while (!is_below(regions_[below].upper, upper, v)) {
            below = regions_[below].below;
            require(below != NONE);
        }
        const int region = static_cast<int>(regions_.size());
        const int over = regions_[below].above;
        regions_.push_back({upper, over, below});
        regions_[over].below = region;
        regions_[below].above = region;
        halves_[upper].region = region;
    }

    void finish_region(int region) {
        const Region &r = regions_[region];
        Face &face = faces_[halves_[r.upper].face];
        face.inside = r.inside;
        face.edge = r.upper;
        halves_[r.upper].region = NONE;
        regions_[r.above].below = r.below;
        regions_[r.below].above = r.above;
    }

    void replace_placeholder(int region, int e) {
        remove(regions_[region].upper);
        regions_[region].upper = e;
        regions_[region].placeholder = false;
        halves_[e].region = region;
    }

    // neighbouring edges have to stay in order up to the nearer right end
    void check_order(int region) const {
        const int below = regions_[region].below;
        const int up = regions_[region].upper;
        const int lo = regions_[below].upper;
        if (halves_[up].corner == halves_[lo].corner) {
            return;
        }
        require(before(start(up), start(lo)) ? height(end(lo), start(up), start(lo)) > 0.0F
                                             : height(end(up), start(lo), start(up)) < 0.0F);
    }

    // starts a region under each edge that leaves v to the right, from `first` round to `last`
    void open_regions(int above, int first, int last, int top_left, int v) {
        int e = first;
        do {
            add_region(above, other(e), v);
            e = around(e);
        } while (e != last);
        int behind = top_left == NONE ? around(other(regions_[regions_[above].below].upper)) : top_left;
        int region = above;
        for (;;) {
            check_order(region);
            const int below = regions_[region].below;
            e = other(regions_[below].upper);
            if (halves_[e].corner != v) {
                return;
            }
            if (around(e) != behind) {
                reattach(e, behind);
            }
            regions_[below].inside = regions_[region].inside != is_outline(e);
            region = below;
            behind = e;
        }
    }

    // finishes the regions whose upper edges end at v and returns the lowest of those edges
    int close_regions(int region, int v) {
        for (;;) {
            const int upper = regions_[region].upper;
            const int below = regions_[region].below;
            const int e = regions_[below].upper;
            finish_region(region);
            if (halves_[e].corner != v) {
                require(!regions_[below].placeholder);
                return upper;
            }
            require(around(upper) == e);
            region = below;
        }
    }

    // v has edges to the left only: hold a place for the edge that will cut the strip here
    void merge_strips(int above, int bottom_left, int v) {
        const int below = regions_[above].below;
        if (regions_[above].above == NONE && regions_[below].below == NONE) {
            return;
        }
        const int up = regions_[above].upper;
        const int lo = regions_[below].upper;
        check_order(above);
        const int e = connect(previous(bottom_left), before(start(lo), start(up)) ? around_back(lo) : up);
        open_regions(above, e, around(e), around(e), v);
        regions_[halves_[other(e)].region].placeholder = true;
    }

    // v has edges to the right only: cut the strip it lies in, back to the last corner on that strip
    void split_strip(int v) {
        const int edge = corners_[v].edge;
        int above = 0;
        while (!is_below(other(edge), regions_[above].upper, v)) {
            above = regions_[above].above;
            require(above != NONE);
        }
        const int below = regions_[above].below;
        require(below != NONE);
        const int up = regions_[above].upper;
        const int lo = regions_[below].upper;
        require(height(end(up), corners_[v], start(up)) != 0.0F);
        const int region = before(end(lo), end(up)) ? above : below;
        if (!regions_[above].inside && !regions_[region].placeholder) {
            open_regions(above, edge, edge, NONE, v);
            return;
        }
        const int e = region == above ? connect(other(edge), next(up)) : other(connect(other(around(other(lo))), edge));
        if (regions_[region].placeholder) {
            replace_placeholder(region, e);
        } else {
            add_region(above, e, v);
            const int added = halves_[e].region;
            regions_[added].inside = regions_[regions_[added].above].inside;
        }
        visit(v);
    }

    void visit(int v) {
        const int first = corners_[v].edge;
        int e = first;
        while (halves_[e].region == NONE) {
            e = around(e);
            if (e == first) {
                split_strip(v);
                return;
            }
        }
        int above = halves_[e].region;
        while (halves_[regions_[above].upper].corner == v) {
            above = regions_[above].above;
        }
        require(!regions_[above].placeholder);
        const int top = regions_[above].below;
        const int top_left = regions_[top].upper;
        const int bottom_left = close_regions(top, v);
        if (around(bottom_left) == top_left) {
            merge_strips(above, bottom_left, v);
        } else {
            open_regions(above, around(bottom_left), top_left, top_left, v);
        }
    }

    // an edge past the outline on every side, so that each corner has a region above and below it
    void add_border(float left, float right, float t) {
        const int e = static_cast<int>(halves_.size());
        const int corner = static_cast<int>(corners_.size());
        corners_.push_back({right, t, e});
        corners_.push_back({left, t, e + 1});
        halves_.push_back({corner, e, e + 1, NONE});
        halves_.push_back({corner + 1, e + 1, e, NONE});
        regions_.push_back({e});
    }

    void sweep() {
        std::vector<int> order(size_);
        std::iota(order.begin(), order.end(), 0);
        std::ranges::sort(order, [&](int a, int b) { return a != b && !before(corners_[b], corners_[a]); });
        for (int i = 1; i < size_; ++i) {
            require(!before(corners_[order[i]], corners_[order[i - 1]]));
        }
        const auto [low, high] = std::ranges::minmax(corners_, {}, &Corner::t);
        const float left = corners_[order.front()].s;
        const float right = corners_[order.back()].s;
        const float width = (right - left) + 0.01F;
        const float tall = (high.t - low.t) + 0.01F;
        add_border(left - width, right + width, low.t - tall);
        add_border(left - width, right + width, high.t + tall);
        regions_[0].above = 1;
        regions_[1].below = 0;
        for (const int v : order) {
            visit(v);
        }
    }

    // cutting the regions into convex pieces

    void drop_two_sided_faces() {
        for (const int face : std::vector<int>(face_order_)) {
            const int e = faces_[face].edge;
            if (next(next(e)) == e) {
                remove(e);
            }
        }
    }

    [[nodiscard]] bool goes_right(int e) const { return before(start(e), end(e)); }

    // works along the upper and lower chains of a face at once, cutting off triangles as soon as they fit
    void triangulate(int face) {
        int up = faces_[face].edge;
        while (!goes_right(up)) {
            up = previous(up);
        }
        while (goes_right(up)) {
            up = next(up);
        }
        int lo = previous(up);
        while (next(up) != lo) {
            if (before(end(up), start(lo))) {
                while (next(lo) != up && (!goes_right(next(lo)) || height(start(lo), end(lo), end(next(lo))) < 0.0F)) {
                    lo = other(connect(next(lo), lo));
                }
                lo = previous(lo);
            } else {
                while (next(lo) != up &&
                       (goes_right(previous(up)) || height(end(up), start(up), start(previous(up))) > 0.0F)) {
                    up = other(connect(up, previous(up)));
                }
                up = next(up);
            }
        }
        while (next(next(lo)) != up) {
            lo = other(connect(next(lo), lo));
        }
    }

    [[nodiscard]] int corner_count(int face) const {
        int n = 0;
        for_loop(faces_[face].edge, [&](int) { ++n; });
        return n;
    }

    // removes each cut whose two sides still make one convex piece
    void merge() {
        for (const int e : std::vector<int>(edge_order_)) {
            const int left = halves_[e].face;
            const int right = halves_[other(e)].face;
            if (is_outline(e) || !faces_[left].inside || !faces_[right].inside ||
                corner_count(left) + corner_count(right) - 2 > MAX_CORNERS) {
                continue;
            }
            if (turns_left(start(previous(e)), start(e), end(next(other(e)))) &&
                turns_left(start(previous(other(e))), end(e), end(next(e)))) {
                remove(e);
            }
        }
    }
};

} // namespace cut_detail

// cuts a simple outline into convex pieces of at most 8 corners, in the order in which the game makes them
[[nodiscard]] inline std::vector<std::vector<b2Vec2>> cut(std::span<const b2Vec2> outline) {
    return cut_detail::Cutter(outline).run();
}

} // namespace goi
