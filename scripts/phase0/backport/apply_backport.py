"""Backport AIDASoft/DD4hep#1717 (63d1ae1 + be75511) onto the ColliderML fork commit a3fdbc4.

Only DDG4/src/Geant4InputHandling.cpp :: generatePrimaries changes.  Upstream's world-volume check (from two
2026-09-08 commits that the fork does not have) is left out; the fork never had it, so behaviour for primaries
outside the world volume is unchanged.  The debug line "V4 is here" from 63d1ae1 is not carried (be75511 removed it).
Usage: python3 apply_backport.py <path/to/Geant4InputHandling.cpp>
"""
import hashlib, sys
from pathlib import Path

ORIG_SHA = "1221af1507d56270ab37330b6fdfd986c611d499c68f733e5e158e7446a26872"
p = Path(sys.argv[1])
src = p.read_bytes()
if hashlib.sha256(src).hexdigest() != ORIG_SHA:
    sys.exit(f"refusing: {p} is not the a3fdbc4 file (sha256 {hashlib.sha256(src).hexdigest()})")
s = src.decode()

def swap(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit(f"anchor found {n} times, expected {count}:\n{old}")
    s = s.replace(old, new)

# be75511: includes
swap("#include <stdexcept>\n#include <limits>\n#include <cmath>\n",
     "#include <array>\n#include <cmath>\n#include <limits>\n#include <map>\n#include <stdexcept>\n")

# 63d1ae1: one G4PrimaryVertex per (x, y, z, t) start point of the relevant primaries
swap("""    Geant4PrimaryInteraction::VertexMap::iterator ivfnd, iv, ivend;
    for(Interaction::VertexMap::const_iterator iend=vm.end(),i=vm.begin(); i!=iend; ++i)  {
      for( Geant4Vertex* v : (*i).second ){

        int num_part = 0;
        G4PrimaryVertex* v4 = new G4PrimaryVertex(v->x,v->y,v->z,v->time);
        event->AddPrimaryVertex(v4);
        caller->print("+++++ G4PrimaryVertex at (%+.2e,%+.2e,%+.2e) [mm] %+.2e [ns]",
                      v->x/CLHEP::mm,v->y/CLHEP::mm,v->z/CLHEP::mm,v->time/CLHEP::ns);
""", """    Geant4PrimaryInteraction::VertexMap::iterator ivfnd, iv, ivend;
    // One G4PrimaryVertex per start point and time, shared by all relevant primaries starting there
    // [OFFSET-4D backport of AIDASoft/DD4hep#1717: 63d1ae1 + be75511, without the world-volume check]
    std::map<std::array<double,4>, G4PrimaryVertex*> starts;
    for(Interaction::VertexMap::const_iterator iend=vm.end(),i=vm.begin(); i!=iend; ++i)  {
      for( Geant4Vertex* v : (*i).second ){

        int num_part = 0;
""")
swap("""              reason.set(G4PARTICLE_PRIMARY);
              v4->SetPrimary(p4);
""", """              reason.set(G4PARTICLE_PRIMARY);
              // Every primary starts at its own production point and time
              // we benefit from the selection of actual particles in getRelevant
              std::array<double,4> start{r->vsx, r->vsy, r->vsz, r->time};
              G4PrimaryVertex*& v4 = starts[start];
              if ( !v4 )  {
                caller->print("+++++ G4PrimaryVertex at (%+.2e,%+.2e,%+.2e) [mm] %+.2e [ns]",
                              r->vsx/CLHEP::mm, r->vsy/CLHEP::mm, r->vsz/CLHEP::mm, r->time/CLHEP::ns);

                v4 = new G4PrimaryVertex(start[0], start[1], start[2], start[3]);
                event->AddPrimaryVertex(v4);
              }
              v4->SetPrimary(p4);
""")
# be75511: print all start vertices once, after the loops
swap("""            }
          }
        }
        if(caller->outputLevel() <= VERBOSE){
          v4->Print();
        }
      }
    }
    for( const auto& vtx : prim )   {""", """            }
          }
        }
      }
    }
    if(caller->outputLevel() <= VERBOSE){
      for (auto const& v4: starts) {
        v4.second->Print();
      }
    }
    for( const auto& vtx : prim )   {""")
p.write_bytes(s.encode())
print("patched", p, hashlib.sha256(s.encode()).hexdigest())
