// Box2D 2.3.1 smoke test: a box falls and rests on static ground under GOI's solver settings (g (0, -30), dt 1/120, 300 and 30 iterations)
#include <Box2D/Box2D.h>
#include <cstdio>

int main() {
    printf("Box2D version: %d.%d.%d\n", b2_version.major, b2_version.minor, b2_version.revision);

    b2World world(b2Vec2(0.0f, -30.0f));

    // static ground at y=0
    b2BodyDef gbd; gbd.position.Set(0.0f, 0.0f);
    b2Body* ground = world.CreateBody(&gbd);
    b2PolygonShape gbox; gbox.SetAsBox(50.0f, 0.5f);
    ground->CreateFixture(&gbox, 0.0f);

    // dynamic box dropped from y=10
    b2BodyDef bd; bd.type = b2_dynamicBody; bd.position.Set(0.0f, 10.0f);
    b2Body* box = world.CreateBody(&bd);
    b2PolygonShape shape; shape.SetAsBox(0.5f, 0.5f);
    b2FixtureDef fd; fd.shape = &shape; fd.density = 1.0f; fd.friction = 0.4f;
    box->CreateFixture(&fd);

    const float dt = 1.0f / 120.0f;
    const int velIters = 300, posIters = 30;
    for (int i = 0; i < 600; ++i) {  // 5 s
        world.Step(dt, velIters, posIters);
    }
    b2Vec2 p = box->GetPosition();
    printf("box rest position: (%.6f, %.6f)  angle=%.6f\n", p.x, p.y, box->GetAngle());
    // rest y should be ~1.0: ground top 0.5 plus box half 0.5
    bool ok = (p.y > 0.9f && p.y < 1.1f);
    printf("SETTLE %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
