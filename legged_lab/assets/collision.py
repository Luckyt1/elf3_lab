"""Helpers for scene-local USD collision overrides."""

from pxr import Usd, UsdPhysics


def disable_body_collisions(bodies, body_names):
    for name in body_names:
        body = bodies[name]
        stage = body.GetStage()
        collider_paths = [
            prim.GetPath()
            for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies())
            if prim.HasAPI(UsdPhysics.CollisionAPI)
        ]
        if not collider_paths:
            raise ValueError(f"Missing collider under {name}")
        for path in collider_paths:
            prim = stage.GetPrimAtPath(path)
            # Instance proxies cannot be edited. Uninstance their enclosing prim in this scene.
            while prim.IsInstanceProxy():
                instance = prim.GetParent()
                while instance.IsInstanceProxy():
                    instance = instance.GetParent()
                if not instance.SetInstanceable(False):
                    raise RuntimeError(f"Could not uninstance collision geometry {instance.GetPath()}")
                prim = stage.GetPrimAtPath(path)
            if not UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False):
                raise RuntimeError(f"Could not disable collider {path}")
