# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

from legged_lab.envs.base.base_env import BaseEnv
from legged_lab.envs.base.base_env_config import BaseAgentCfg, BaseEnvCfg


from legged_lab.envs.tienkung.run_cfg import TienKungRunAgentCfg, TienKungRunFlatEnvCfg
from legged_lab.envs.tienkung.run_with_sensor_cfg import (
    TienKungRunWithSensorAgentCfg,
    TienKungRunWithSensorFlatEnvCfg,
)
from legged_lab.envs.tienkung.tienkung_env import TienKungEnv
from legged_lab.envs.tienkung.walk_cfg import (
    TienKungWalkAgentCfg,
    TienKungWalkFlatEnvCfg,
)
from legged_lab.envs.tienkung.walk_with_sensor_cfg import (
    TienKungWalkWithSensorAgentCfg,
    TienKungWalkWithSensorFlatEnvCfg,
)

from legged_lab.envs.elf3.elf3_env import Elf3Env
from legged_lab.envs.elf3.walk_cfg import (
    Elf3WalkAgentCfg,
    Elf3WalkFlatEnvCfg,
)


from legged_lab.utils.task_registry import task_registry

task_registry.register("walk", TienKungEnv, TienKungWalkFlatEnvCfg(), TienKungWalkAgentCfg())
task_registry.register("run", TienKungEnv, TienKungRunFlatEnvCfg(), TienKungRunAgentCfg())
task_registry.register(
    "walk_with_sensor", TienKungEnv, TienKungWalkWithSensorFlatEnvCfg(), TienKungWalkWithSensorAgentCfg()
)
task_registry.register(
    "run_with_sensor", TienKungEnv, TienKungRunWithSensorFlatEnvCfg(), TienKungRunWithSensorAgentCfg()
)

task_registry.register("walk_elf3", Elf3Env, Elf3WalkFlatEnvCfg(), Elf3WalkAgentCfg())

from legged_lab.envs.xmz.motion import FIXED_ARM_EXPERT as _XMZ_FIXED_ARM_EXPERT
from legged_lab.envs.xmz.walk_cfg import XmzWalkAgentCfg, XmzWalkCfg
from legged_lab.envs.xmz.walk_env import XmzEnv

if _XMZ_FIXED_ARM_EXPERT.is_dir():
    task_registry.register("walk_xmz", XmzEnv, XmzWalkCfg(), XmzWalkAgentCfg())


from legged_lab.envs.elf3.modelhand_walk_cfg import Elf3ModelHandEnv, Elf3ModelHandWalkAgentCfg, Elf3ModelHandWalkCfg

task_registry.register(
    "walk_elf3_modelhand", Elf3ModelHandEnv, Elf3ModelHandWalkCfg(), Elf3ModelHandWalkAgentCfg()
)


from legged_lab.envs.gl_165.stand_urdf import URDF as _GL165_URDF

if _GL165_URDF.is_file():
    from legged_lab.envs.gl_165.stand_cfg import Gl165StandAgentCfg
    from legged_lab.envs.gl_165.stand_urdf import Gl165UrdfStandCfg, Gl165UrdfStandEnv
    from legged_lab.envs.gl_165.walk_urdf import Gl165UrdfWalkCfg, Gl165UrdfWalkEnv
    from legged_lab.envs.gl_165.xmz_profile import Gl165XmzAgentCfg, Gl165XmzCfg, Gl165XmzEnv, Gl165XmzStandCfg

    task_registry.register(
        "stand_gl165_urdf_ppo", Gl165UrdfStandEnv, Gl165UrdfStandCfg(),
        Gl165StandAgentCfg(experiment_name="stand_gl165_urdf_ppo"),
    )
    task_registry.register(
        "walk_gl165_urdf_ppo", Gl165UrdfWalkEnv, Gl165UrdfWalkCfg(),
        Gl165StandAgentCfg(experiment_name="walk_gl165_urdf_ppo"),
    )
    task_registry.register("walk_gl165_xmz_ppo", Gl165XmzEnv, Gl165XmzCfg(), Gl165XmzAgentCfg())
    task_registry.register(
        "stand_gl165_xmz_ppo", Gl165XmzEnv, Gl165XmzStandCfg(),
        Gl165XmzAgentCfg(experiment_name="stand_gl165_xmz_ppo"),
    )
