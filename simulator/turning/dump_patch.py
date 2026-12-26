# SPDX-License-Identifier: EPL-2.0
# Copyright (C) 2001-2026 German Aerospace Center (DLR) and others.
# Translated from and changed after Eclipse SUMO 1.29.0 (https://eclipse.dev/sumo), December 2026, by Saurav Rekapalli.
# See ../README.md for what was changed and ../LICENSE for the terms.
"""Lets a SUMO 1.29 built from source write a network as its simulation sees it, to the file named in SF_DUMP. The fast simulator reads those files (nets/*.dump).
dump_patch.py SUMO_SOURCE_FOLDER, then build SUMO and run mknets.py"""
import pathlib, sys
FILE = pathlib.Path(sys.argv[1]) / "src/microsim/MSLink.cpp"
t = FILE.read_text()
dump = r'''
    if (const char* sfOut = std::getenv("SF_DUMP")) {
        std::ofstream o(sfOut); o << std::setprecision(17);
        std::vector<std::string> ids; MSLane::insertIDs(ids); std::sort(ids.begin(), ids.end());
        for (const std::string& id : ids) {
            MSLane* l = MSLane::dictionary(id); const MSLane* p = l->getLogicalPredecessorLane();
            o << "LANE " << id << " " << l->getNumericalID() << " " << l->getLength() << " " << l->getSpeedLimit() << " " << l->isInternal() << " " << (p ? p->getID() : "-") << " " << l->getEdge().getID() << " "
              << (l->isInternal() ? l->getEdge().getFromJunction()->getID() : "-") << " " << (l->getEdge().getToJunction() ? l->getEdge().getToJunction()->getID() : "-") << " " << l->getEdge().isFringe() << "\n";
            for (MSLink* k : l->getLinkCont()) {
                o << "LINK " << id << " " << k->myLane->getID() << " " << (k->myInternalLane ? k->myInternalLane->getID() : "-") << " " << (k->myInternalLaneBefore ? k->myInternalLaneBefore->getID() : "-") << " "
                  << (char)k->myState << " " << k->myIndex << " " << (k->myLogic ? k->myLogic->getID() : "-") << " " << k->myTLIndex << " " << k->myLength << " " << k->myFoeVisibilityDistance << " "
                  << k->myHasFoes << " " << k->myAmCont << " " << k->myKeepClear << " " << k->isEntryLink() << " " << k->isExitLink() << " " << k->isInternalJunctionLink() << " " << k->isExitLinkAfterInternalJunction() << " "
                  << (char)k->myDirection << " " << (k->myRadius == std::numeric_limits<double>::max() ? -1. : k->myRadius) << " ";
                const MSJunctionLogic* lg = k->myJunction ? k->myJunction->getLogic() : nullptr; for (int b = 0; b < 12; b++) o << (lg != nullptr && k->myIndex >= 0 && k->isEntryLink() ? (int)lg->getResponseFor(k->myIndex).test(b) : 0); o << "\n";
                for (const MSLink* f : k->myFoeLinks) o << "FOELINK " << f->myLaneBefore->getID() << " " << f->getViaLaneOrLane()->getID() << "\n";
                if (k->fromInternalLane()) for (int i = 0; i < (int)k->myFoeLanes.size(); i++) {
                    const MSLink* fx = k->myFoeLanes[i]->getLinkCont()[0]; const ConflictInfo& c = k->myConflicts[i];
                    o << "FOELANE " << k->myFoeLanes[i]->getID() << " " << c.getLengthBehindCrossing(k) << " " << c.conflictSize << " " << c.getFoeLengthBehindCrossing(fx) << " " << c.getFoeConflictSize(fx) << " " << c.flag << "\n";
                }
            }
        }
    }
'''
a = "    myRecheck.clear();\n}\n"
assert t.count(a) == 1
t = t.replace(a, "    myRecheck.clear();\n" + dump + "}\n")
t = t.replace('#include "MSLink.h"', '#include "MSLink.h"\n#include <fstream>\n#include <iomanip>\n#include <cstdlib>\n#include "MSJunctionControl.h"\n#include "MSJunctionLogic.h"\n#include "MSLogicJunction.h"\n#include <microsim/traffic_lights/MSTrafficLightLogic.h>', 1)
FILE.write_text(t)
