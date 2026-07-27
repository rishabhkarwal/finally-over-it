#include "goi_world.hpp"
#include "../third_party/json.hpp"
#include <fstream>
#include <stdexcept>

using json = nlohmann::json;

namespace goi {

static b2Vec2 vec(const json& a) { return b2Vec2((float)a[0], (float)a[1]); }

GOIWorld::GOIWorld(const std::string& spec_path) {
    std::ifstream f(spec_path);
    if (!f) throw std::runtime_error("cannot open spec: " + spec_path);
    json spec; f >> spec;

    const auto& g = spec["globals"];
    dt = (float)g["dt"];
    velIters = (int)g["velocityIterations"];
    posIters = (int)g["positionIterations"];
    world = new b2World(vec(g["gravity"]));

    // bodies, index-aligned with the spec
    for (const auto& bj : spec["bodies"]) {
        b2BodyDef bd;
        int btype = bj["type"];                 // 0 static, 1 kinematic, 2 dynamic
        bd.type = (b2BodyType)btype;
        bd.position = vec(bj["position"]);
        bd.angle = (float)bj["angle"];
        bd.linearDamping = (float)bj["linearDamping"];
        bd.angularDamping = (float)bj["angularDamping"];
        bd.fixedRotation = (bool)bj["fixedRotation"];
        bd.gravityScale = (float)bj["gravityScale"];
        b2Body* body = world->CreateBody(&bd);

        for (const auto& fj : bj["fixtures"]) {
            b2FixtureDef fd;
            fd.friction = (float)fj["friction"];
            fd.restitution = (float)fj["restitution"];
            fd.isSensor = (bool)fj["isSensor"];
            fd.density = 1.0f;  // unused: mass is stamped with SetMassData below
            fd.filter.categoryBits = (uint16)(int)fj["categoryBits"];
            fd.filter.maskBits = (uint16)(int)fj["maskBits"];
            fd.filter.groupIndex = (int16)(int)fj["groupIndex"];

            int stype = fj["shape_type"];        // 0 circle, 1 edge, 2 polygon, 3 chain
            if (stype == 0) {  // circle
                b2CircleShape cs;
                cs.m_radius = (float)fj["radius"];
                cs.m_p = vec(fj["center"]);
                fd.shape = &cs;
                body->CreateFixture(&fd);
            } else {
                std::vector<b2Vec2> verts;
                for (const auto& v : fj["vertices"]) verts.push_back(vec(v));
                bool is_loop = fj.value("is_loop", false);
                if (is_loop || stype == 3) {
                    b2ChainShape ch;
                    ch.CreateLoop(verts.data(), (int32)verts.size());
                    fd.shape = &ch;
                    body->CreateFixture(&fd);
                } else {
#ifdef GOI_DEBUG_POLY
                    fprintf(stderr, "poly body=%zu iid=%s nverts=%zu\n",
                            bodies.size(),
                            bj.value("instanceId", std::string("null")).c_str(),
                            verts.size());
#endif
                    b2PolygonShape ps;
                    ps.Set(verts.data(), (int32)verts.size());
                    fd.shape = &ps;
                    body->CreateFixture(&fd);
                }
            }
        }

        // stamp the resolved mass data so dynamics match the oracle whatever the density
        if (btype == 2 /*dynamic*/) {
            b2MassData md;
            md.mass = (float)bj["mass"];
            md.I = (float)bj["I"];
            md.center = vec(bj["com"]);
            body->SetMassData(&md);
        }
        bodies.push_back(body);
    }

    // joints
    for (const auto& jj : spec["joints"]) {
        int t = jj["type"];
        b2Body* A = bodies[(int)jj["bodyA"]];
        b2Body* B = bodies[(int)jj["bodyB"]];
        b2Vec2 la = vec(jj["localAnchorA"]);
        b2Vec2 lb = vec(jj["localAnchorB"]);
        float ref = (float)jj["referenceAngle"];
        bool collide = jj.value("collideConnected", false);

        if (t == 1) {  // revolute
            b2RevoluteJointDef d;
            d.bodyA = A; d.bodyB = B;
            d.localAnchorA = la; d.localAnchorB = lb;
            d.referenceAngle = ref;
            d.collideConnected = collide;
            d.enableLimit = jj.value("enableLimit", true);
            d.lowerAngle = (float)jj["lowerLimit"];
            d.upperAngle = (float)jj["upperLimit"];
            d.enableMotor = jj.value("enableMotor", true);
            d.motorSpeed = (float)jj["motorSpeed"];
            d.maxMotorTorque = (float)jj["maxMotorTorque"];
            b2Joint* j = world->CreateJoint(&d);
            if (jj["name"] == spec["roles"].value("hj", ""))
                hj = (b2RevoluteJoint*)j;
        } else if (t == 2) {  // prismatic
            b2PrismaticJointDef d;
            d.bodyA = A; d.bodyB = B;
            d.localAnchorA = la; d.localAnchorB = lb;
            d.localAxisA = vec(jj["localAxisA"]);
            d.referenceAngle = ref;
            d.collideConnected = collide;
            d.enableLimit = jj.value("enableLimit", true);
            d.lowerTranslation = (float)jj["lowerTranslation"];
            d.upperTranslation = (float)jj["upperTranslation"];
            d.enableMotor = jj.value("enableMotor", true);
            d.motorSpeed = (float)jj["motorSpeed"];
            d.maxMotorForce = (float)jj["maxMotorForce"];
            b2Joint* j = world->CreateJoint(&d);
            if (jj["name"] == spec["roles"].value("sj", ""))
                sj = (b2PrismaticJoint*)j;
        } else if (t == 8) {  // weld
            b2WeldJointDef d;
            d.bodyA = A; d.bodyB = B;
            d.localAnchorA = la; d.localAnchorB = lb;
            d.referenceAngle = ref;
            d.collideConnected = collide;
            world->CreateJoint(&d);
        } else {
            throw std::runtime_error("unknown joint type " + std::to_string(t));
        }
    }

    // rig bodies by canonical name from spec "rig_roles", the same ones the oracle's control law reads
    const auto& rr = spec["rig_roles"];
    if (rr.contains("Player")) pot = bodies[(int)rr["Player"]];
    if (rr.contains("Hub"))    hub = bodies[(int)rr["Hub"]];
    if (rr.contains("Tip"))    tip = bodies[(int)rr["Tip"]];
    if (rr.contains("Cursor")) cursor = bodies[(int)rr["Cursor"]];
}

GOIWorld::~GOIWorld() { delete world; }

void GOIWorld::step() { world->Step(dt, velIters, posIters); }

}  // namespace goi
