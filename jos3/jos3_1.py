# -*- coding: utf-8 -*-
import csv
import datetime as dt
import math
import os

import numpy as np

# Conversion helpers
KCAL_TO_J = 4184.0      # 千卡到焦耳的转换系数（1千卡 = 4184焦耳）
SECONDS_PER_DAY = 24 * 60 * 60      # 每天的秒数（24小时×60分钟×60秒）

# Canonical literature references that inform the energy balance implementation.
# These entries are used when reporting the symbolic formulas so downstream tools
# can attribute each constraint to the peer-reviewed source that motivated it.
ENERGY_BUDGET_REFERENCE_LIBRARY = {
    "FAO2004": {
        "citation": (
            "FAO/WHO/UNU Expert Consultation. (2004). Human energy requirements. "
            "FAO Food and Nutrition Technical Report Series 1. Food and "
            "Agriculture Organization of the United Nations. https://doi.org/10.4060/y5686e"
        )
    },
    "Hall2011": {
        "citation": (
            "Hall, K. D., Sacks, G., Chandramohan, D., Chow, C. C., Wang, Y. C., "
            "Gortmaker, S. L., & Swinburn, B. A. (2011). Quantification of the effect "
            "of energy imbalance on bodyweight. The Lancet, 378(9793), 826-837. "
            "https://doi.org/10.1016/S0140-6736(11)60812-X"
        )
    },
    "Chow2008": {
        "citation": (
            "Chow, C. C., & Hall, K. D. (2008). The dynamics of human body weight "
            "change. PLOS Computational Biology, 4(3), e1000045. "
            "https://doi.org/10.1371/journal.pcbi.1000045"
        )
    },
    "Boirie1997": {
        "citation": (
            "Boirie, Y., Dangin, M., Gachon, P., Vasson, M. P., Maubois, J. L., & "
            "Beaufrère, B. (1997). Slow and fast dietary proteins differently "
            "modulate postprandial protein accretion. Proceedings of the National "
            "Academy of Sciences of the USA, 94(26), 14930-14935. "
            "https://doi.org/10.1073/pnas.94.26.14930"
        )
    },
}

# ---------------------------------------------------------------------------
# Compatibility helpers
# ---------------------------------------------------------------------------
# Some historical builds accidentally decorated setters with ``@propert``
# instead of ``@property``.  Defining ``propert`` as an alias ensures those
# typos do not break imports for users that rely on packaged wheels generated
# from older commits.
propert = property
# 相对路径导入
try:
    from . import thermoregulation as threg
    from . import matrix
    from .matrix import NUM_NODES, INDEX, VINDEX, BODY_NAMES, remove_bodyname
    from .comfmod import preferred_temp
    from . import construction as cons
    from .construction import _BSAst
    from .params import ALL_OUT_PARAMS, show_outparam_docs
# 绝对路径导入（调试用）
except ImportError:
    from jos3 import thermoregulation as threg
    from jos3 import matrix
    from jos3.matrix import NUM_NODES, INDEX, VINDEX, BODY_NAMES, remove_bodyname
    from jos3.comfmod import preferred_temp
    from jos3 import construction as cons
    from jos3.construction import _BSAst
    from jos3.params import ALL_OUT_PARAMS, show_outparam_docs

class JOS3():
    """
    JOS-3是一个人体体温调节的数值模拟模型。

    参数说明
    -------
    height : float, 可选
        身高 [米]。默认值为1.72。
    weight : float, 可选
        体重 [千克]。默认值为74.43。
    fat : float, 可选
        体脂率 [%]。默认值为15。
    age : int, 可选
        年龄 [岁]。默认值为20。
    sex : str, 可选
        性别，"male"（男性）或 "female"（女性）。默认值为"male"。
    ci : float, 可选
        心指数 [升/分钟/平方米]。默认值为2.6432。
    bmr_equation : str, 可选
        选择基础代谢率（BMR）计算公式。默认值为"harris-benedict"。
        若使用日本人的公式，输入"japanese"。
    bsa_equation : str, 可选
        选择体表面积（BSA）计算公式。
        可选值："dubois", "fujimoto", "kruazumi", "takahira"。
        默认值为"dubois"。
    ex_output : None, list 或 "all", 可选
        若需要额外的输出参数，以列表形式指定参数，如["BFsk", "BFcr", "Tar"]。
        若ex_output为"all"，则输出所有参数。
        默认值为None，仅输出主要参数（如全身皮肤温度）。


    设置器与获取器
    -------
    环境条件的输入参数通过设置器（Setter）形式设置。
    若为不同身体部位设置不同条件，需输入列表。
    列表输入必须为17个元素，对应以下身体部位：
    "Head", "Neck", "Chest", "Back", "Pelvis", "LShoulder", "LArm", "LHand",
    "RShoulder", "RArm", "RHand", "LThigh", "LLeg", "LFoot", "RThigh", "RLeg", "RFoot"

    Ta : float 或 list
        空气温度 [摄氏度]。
    Tr : float 或 list
        平均辐射温度 [摄氏度]。
    To : float 或 list
        操作温度 [摄氏度]。
    Va : float 或 list
        空气流速 [米/秒]。
    RH : float 或 list
        相对湿度 [%]。
    Icl : float 或 list
        服装热阻 [clo]。
    PAR : float
        身体活动系数 [-]。
        等于代谢率与基础代谢率的比值。
        休息时的PAR为1.2。
    posture : str
        选择姿势：standing（站立）、sitting（坐姿）或lying（躺姿）。
    bodytemp : numpy.ndarray (85,)
        JOS-3模型的所有体部温度


    获取器（Getter）
    -------
    JOS3提供一些实用的获取器以查看当前参数。

    BSA : numpy.ndarray (17,)
        各身体部位的体表面积 [平方米]。
    Rt : numpy.ndarray (17,)
        各身体部位皮肤与环境之间的干热阻 [K·平方米/W]。
    Ret : numpy.ndarray (17,)
        各身体部位皮肤与环境之间的湿热阻 [Pa·平方米/W]。
    Wet : numpy.ndarray (17,)
        各身体部位的皮肤湿润度 [-]。
    WetMean : float
        全身平均皮肤湿润度 [-]。
    TskMean : float
        全身平均皮肤温度 [°C]。
    Tsk : numpy.ndarray (17,)
        各身体部位的皮肤温度 [°C]。
    Tcr : numpy.ndarray (17,)
        各身体部位的核心温度 [°C]。
    Tcb : numpy.ndarray (1,)
        核心体温 [摄氏度]。
    Tar : numpy.ndarray (17,)
        各身体部位的动脉温度 [°C]。
    Tve : numpy.ndarray (17,)
        各身体部位的静脉温度 [°C]。
    Tsve : numpy.ndarray (12,)
        各身体部位的浅静脉温度 [°C]。
    Tms : numpy.ndarray (2,)
        头部和躯干的肌肉温度 [°C]。
    Tfat : numpy.ndarray (2,)
        头部和躯干的脂肪温度 [°C]。
    BMR : float
        基础代谢率 [W/平方米]。


    """


    def __init__(
            self,
            height=1.72,
            weight=74.43,
            fat=15,
            age=20,
            sex="male",
            ci=2.59,
            bmr_equation="harris-benedict",
            bsa_equation="dubois",
            ex_output=None,
            ):

        # 初始化模型参数
        self._height = height  # 身高
        self._weight = weight  # 体重
        self._fat = fat  # 体脂率
        self._sex = sex  # 性别
        self._age = age  # 年龄
        self._ci = ci  # 心指数
        self._bmr_equation = bmr_equation  # BMR计算公式
        self._bsa_equation = bsa_equation  # BSA计算公式（表面积）
        self._ex_output = ex_output  # 额外输出参数设置
        self.total_weight_loss = 0  # 初始化累计体重损失
        # 能量预算（以kcal为基础，内部转换为焦耳）
        default_daily_intake = self._estimate_neutral_daily_energy_intake()
        self._daily_energy_intake_kcal = default_daily_intake
        self._energy_store_min_kcal = max(0.25 * default_daily_intake, 300.0)
        self._energy_store_max_kcal = max(1.75 * default_daily_intake, self._energy_store_min_kcal)
        self._energy_budget_enabled = True
        # 工作产热 [W]
        # 能量状态变量

        self._energy_store_joule = None          # 当前能量储备 [J]
        self._energy_deficit_joule = 0.0         # 能量赤字 [J]
        self._energy_supply_ratio = 1.0
        self._energy_store_release_time_constant = 600.0
        self._metabolic_rate_requested = 0.0
        self._last_basal_energy = 0.0
        self._last_extra_energy = 0.0
        self._last_store_release_limit = 0.0
        self._last_store_energy_used = 0.0
        self._last_intake_surplus_energy = 0.0
        self._energy_time_of_day = 0.0
        # 饮食相关参数
        self._energy_meal_times = np.array([], dtype=float)           # 进餐时间点 [s]
        self._energy_meal_fractions = np.array([], dtype=float)       # 各餐能量比例 [-]
        self._energy_meal_energy_joule = np.array([], dtype=float)    # 各餐能量 [J]
        self._energy_absorption_duration = 2.0 * 3600.0  # 默认2小时吸收窗口 [s]
        self._energy_absorption_events = []              # 正在吸收的餐食事件
        self._energy_pending_absorption = 0.0            # 待吸收能量 [J]

        # 上一步能量计算记录（用于调试和输出）
        self._last_intake_energy = 0.0      # 上一步摄入能量 [J]
        self._last_required_energy = 0.0    # 上一步需求能量 [J]
        self._last_permitted_energy = 0.0   # 上一步允许能量 [J]
        self._last_actual_energy = 0.0      # 上一步实际能量 [J]
        self._last_time_step = 0.0          # 上一步时间步长 [s]

        # 设置进餐时间表（时间点[秒]，占比）
        self._set_meal_schedule([
            #(8 * 3600.0, 0.3),      # 早上8点，占30%
            #(13 * 3600.0, 0.4),     # 中午13点，占40%
            #(19 * 3600.0, 0.3),     # 晚上19点，占30%
        ])
        self._update_energy_budget_bounds(initial_store_kcal=self._daily_energy_intake_kcal)
        # 体表面积 [平方米]
        self._bsa_rate = cons.bsa_rate(height, weight, bsa_equation,)
        # 体表面积比例 [-]
        self._bsa = cons.localbsa(height, weight, bsa_equation,)
        # 血流量比例 [-]
        self._bfb_rate = cons.bfb_rate(height, weight, bsa_equation, age, ci)
        # 热导 [W/K]
        self._cdt = cons.conductance(height, weight, bsa_equation, fat,)
        # 热容 [J/K]
        self._cap = cons.capacity(height, weight, bsa_equation, age, ci)

        # 初始化核心温度设定值和皮肤温度设定值
        self.Tc_set_min = 36.5  # 核心温度设定值 (Havenith模型推荐值为37°C，但可以根据需要微调)
        self.Tsk_set_min = 34   # 皮肤温度设定值 (Havenith模型推荐值)

        # 设定温度 [°C]
        self.setpt_cr = np.ones(17)*37  # 核心
        self.setpt_sk = np.ones(17)*34  # 皮肤

        # 初始体温 [°C]
        self._bodytemp = np.ones(NUM_NODES) * 36

        # 输入条件的默认值
        self._ta = np.ones(17)*28.8  # 空气温度
        self._tr = np.ones(17)*28.8  # 平均辐射温度
        self._rh = np.ones(17)*50  # 相对湿度


        self._ret = None  # 服装蒸发热阻 [Pa·m2/W]
        self._va = np.ones(17)*0.1  # 空气流速
        self._clo = np.zeros(17)  # 服装热阻
        self._iclo = np.ones(17) * 0.45  # 服装蒸发热阻系数

        self._posture = "standing"  # 姿势
        self._hc = None  # 对流换热系数（手动设置）
        self._hr = None  # 辐射换热系数（手动设置）
        self.ex_q = np.zeros(NUM_NODES)  # 额外热量输入
        self._t = dt.timedelta(0)  # 累计时间
        self._cycle = 0  # 循环次数
        self.model_name = "JOS3"  # 模型名称
        # 与行军活动相关的附加输入，默认设为0以便后续计算
        self.load_mass = 0.0  # 负载质量 [kg]
        self.march_speed = 0.0  # 行军速度 [m/s]
        self.snow_depth = 0.0  # 积雪厚度 [cm]
        self.slope = 0.0  # 地面坡度 [%]
        # 模型选项设置
        self.options = {
                "nonshivering_thermogenesis": True,     # 是否考虑非颤抖产热
                "cold_acclimated": False,               # 是否冷适应
                "shivering_threshold": False,           # 颤抖阈值
                "limit_dshiv/dt": False,                # 是否限制颤抖产热变化率
                "bat_positive": False,                  # 是否考虑棕色脂肪
                "ava_zero": False,                      # 是否关闭动静脉吻合
                "shivering": False,}                    # 是否颤抖


        threg.PRE_SHIV = 0  # 重置颤抖相关参数
        self._history = []  # 存储模拟历史数据
        self._t = dt.timedelta(0)  # 累计时间（再次初始化）
        self._cycle = 0  # 循环次数（再次初始化）
        self._atmospheric_pressure = 101.33  # kPa. 用于计算hc和he

        # 重置设定温度
        dictout = self._reset_setpt()
        self._history.append(dictout)  # 保存初始模型参数

    def _reset_setpt(self):
        """
        通过迭代计算重置设定温度。
        注意：输入参数（Ta, Tr, RH, Va, Icl, PAR）和体温也会被重置。

        Returns
        -------
        JOS-3的参数 : dict
        """
        # 在PMV=0的环境下设定操作温度
        # PAR = 1.25
        # 1 met = 58.15 W/平方米
        met = self.BMR * 1.25 / 58.15  # 转换为[met]单位
        self.To = preferred_temp(met=met)  # 设定舒适温度
        self.RH = 50  # 相对湿度设为50%
        self.Va = 0.1  # 空气流速设为0.1m/s
        self.Icl = 0  # 服装热阻设为0
        self.Scl = 0  # 服装蒸发热阻设为0
        self.PAR = 1.25  # 身体活动系数设为1.25

        # 迭代计算
        self.options["ava_zero"] = True  # 关闭动静脉吻合
        for t in range(10):  # 迭代10次达到稳态
            dictout = self._run(dtime=60000, passive=True)  # 长时间被动暴露

        # 设定新的设定温度
        self.setpt_cr = self.Tcr                            # 以当前核心温度为设定值
        self.setpt_sk = self.Tsk                            # 以当前皮肤温度为设定值
        self.options["ava_zero"] = False                    # 恢复动静脉吻合功能



        return dictout


    def simulate(self, times, dtime=60, output=True):
        """
        执行JOS-3模型。

        参数
        ----------
        times : int
            模拟循环次数
        dtime : int 或 float, 可选
            时间步长 [秒]。默认值为60。
        output : bool, 可选
            若不记录参数，设为False。默认值为True。

        Returns
        -------
        None.

        """
        for t in range(times):                                      # 循环指定次数
            self._t += dt.timedelta(0, dtime)                   # 累计时间增加dtime秒
            self._cycle += 1                                        # 循环次数加1
            dictdata = self._run(dtime=dtime, output=output)        # 运行一次模型
            if output:                                              # 若需要记录
                self._history.append(dictdata)                      # 保存结果到历史记录



    def _run(self, dtime=60, passive=False, output=True):
        """
        运行一次模型并获取模型参数。

        参数
        ----------
        dtime : int 或 float, 可选
            时间步长 [秒]。默认值为60。
        passive : bool, 可选
            若运行被动模型（无体温调节），设为True。默认值为False。
        output : bool, 可选
            若不需要参数输出，设为False。默认值为True。
        Returns
        -------
        dictout : dictionary
            输出参数。

        """

        # 确保核心温度和皮肤温度已经正确初始化
        if not hasattr(self, 'Tcr') or not hasattr(self, 'Tsk'):
            raise ValueError("核心温度 Tcr 和皮肤温度 Tsk 未初始化")


        tcr = self.Tcr  # 获取当前核心温度
        tsk = self.Tsk  # 获取当前皮肤温度

        # 对流和辐射换热系数 [W/K·平方米]
        hc = threg.fixed_hc(threg.conv_coef(self._posture, self._va, self._ta, tsk,), self._va)
        # 计算并平均相对对流换热系数
        hr = threg.fixed_hr(threg.rad_coef(self._posture,))
        # 计算并平均辐射换热系数
        # 手动设置（若已指定）
        if self._hc is not None:
            hc = self._hc                       # 使用手动设定的对流换热系数
        if self._hr is not None:
            hr = self._hr                       # 使用手动设定的辐射换热系数

        # 计算体重损失
        # 先初始化e_sweat和res_lh以避免后续错误
        e_sweat = 0
        res_lh = 0
        wlesk = (e_sweat + 0.06 * 0) / 2418  # 皮肤蒸发导致的体重损失（单位：kg）
        wleres = res_lh / 2418  # 呼吸蒸发导致的体重损失（单位：kg）

        # 计算体重损失（单位：克）
        total_weight_loss = (wlesk + wleres) * 1000  # 转换为克

        # 更新累计体重损失
        self.total_weight_loss += total_weight_loss  # 累加体重损失
        # 操作温度 [°C]，干热阻和湿热阻 [平方米·K/W]，[平方米·kPa/W]
        to = threg.operative_temp(self._ta, self._tr, hc, hr,)                                      # 计算操作温度
        r_t = threg.dry_r(hc, hr, self._clo, pt=self._atmospheric_pressure)  # 计算干热阻
        # 计算湿热阻（单位：kPa·m2/W）
        r_et = threg.wet_r(
            hc,
            self._clo,
            iclo=self._iclo,
            pt=self._atmospheric_pressure,
            ret_cl=self._ret,
        )
        #------------------------------------------------------------------
        # 体温调节
        #------------------------------------------------------------------
        # 体温调节设定点
        if passive:  # 被动模型（无调节）
            setpt_cr = tcr.copy()  # 核心温度设定点等于当前值
            setpt_sk = tsk.copy()  # 皮肤温度设定点等于当前值
        else:  # 自动调节模型
            setpt_cr = self.setpt_cr.copy()  # 使用预设核心设定点
            setpt_sk = self.setpt_sk.copy()  # 使用预设皮肤设定点

        # 设定点与实际体温的偏差
        err_cr = tcr - setpt_cr  # 核心温度偏差
        err_sk = tsk - setpt_sk  # 皮肤温度偏差
        # 皮肤湿润度 [-]，Esk, Emax, Esw [W]
        # 皮肤湿润度[-]，皮肤蒸发量、最大蒸发量、出汗量[W]
        # 进行出汗、散热、产热等计算

        wet, e_sk, e_max, e_sweat = threg.evaporation(
        err_cr, err_sk, self.Tsk,
        self._ta, self._rh, r_et,
        self._height, self._weight, self._bsa_equation, self._age)

        # 检查e_sweat是否为None，若是则赋值默认值
        if e_sweat is None:
            e_sweat = 0  # 默认值设为0，可根据需求修改

        # 计算核心温度误差 (Tc_error) 和皮肤温度误差 (Tsk_error)

        Tc_error = self.Tcr - self.Tc_set_min  # 核心温度误差
        Tsk_error = self.Tsk - self.Tsk_set_min  # 皮肤温度误差

        # 计算出汗量，基于Havenith模型的公式
        # 根据文献，出汗量的计算涉及温度差和湿度
        # 这里我们使用一个简单的线性模型，具体系数可以根据需要调整
        some_scaling_factor = 0.07  # 这个系数可以根据文献调整，代表汗腺反应程度
        e_sweat = (Tc_error + Tsk_error) * some_scaling_factor  # 调整出汗量的计算

        # 皮肤蒸发导致的体重损失
        wlesk = (e_sweat + 0.06 * e_max) / 2418
        # 呼吸蒸发导致的体重损失
        wleres = res_lh / 2418


        # 重新计算呼吸蒸发（这里需要确保res_lh已正确计算）
        # 先计算呼吸相关参数
        p_a = threg.antoine(self._ta) * self._rh / 100  # 计算水蒸气压
        # 假设qall已初步计算（实际应在产热计算后更新）
        qall = 0  # 临时初始值
        res_sh, res_lh = threg.resp_heatloss(self._ta[0], p_a[0], qall)  # 计算呼吸显热和潜热损失

        # 根据文献中的公式调整出汗相关计算
        wlesk = (e_sweat + 0.06 * e_max) / 2418  # 皮肤蒸发导致的体重损失
        wleres = res_lh / 2418  # 呼吸蒸发导致的体重损失（单位：kg）

        # 计算体重损失（单位：克）
        total_weight_loss = (wlesk + wleres) * 1000  # 转换为克



        # 皮肤血流量，基础皮肤血流量 [L/h]
        bf_sk = threg.skin_bloodflow(err_cr, err_sk,
                                     self._height, self._weight, self._bsa_equation, self._age, self._ci)

        # 手、足AVA血流量 [L/h]
        bf_ava_hand, bf_ava_foot = threg.ava_bloodflow(err_cr, err_sk,
            self._height, self._weight, self._bsa_equation, self._age, self._ci)
        if self.options["ava_zero"] and passive:
            bf_ava_hand = 0
            bf_ava_foot = 0

        # 颤抖产热 [W]
        mshiv = threg.shivering(
                err_cr, err_sk, tcr, tsk,
                self._height, self._weight, self._bsa_equation, self._age, self._sex, dtime,
                self.options,)

        # 非颤抖产热 [W]
        if self.options["nonshivering_thermogenesis"]:
            mnst = threg.nonshivering(err_cr, err_sk,
                self._height, self._weight, self._bsa_equation, self._age,
                self.options["cold_acclimated"], self.options["bat_positive"])
        else: # 不考虑非颤抖产热
            mnst = np.zeros(17)

        #------------------------------------------------------------------
        # 产热计算
        #------------------------------------------------------------------
        # 基础产热 [W]
        mbase = threg.local_mbase(
                self._height, self._weight, self._age, self._sex,
                self._bmr_equation,)
        mbase_all = sum([m.sum() for m in mbase])       # 总基础产热

        # 基于负载和环境的代谢率 [W]
        metabolic_demand = self.calculate_metabolic_rate()
        metabolic_rate = self._apply_energy_budget(metabolic_demand, dtime)
        bmr_total = threg.basal_met(
            self._height,
            self._weight,
            self._age,
            self._sex,
        )
        if bmr_total > 0:
            par_from_metabolic_rate = metabolic_rate / bmr_total
            # PAR 不应小于 1，否则会导致负的工作代谢率
            self._par = max(par_from_metabolic_rate, 1.0)
        else:
            self._par = 1.0

        # 工作产热 [W]
        mwork = threg.local_mwork(mbase_all, self._par)

        # 核心、肌肉、脂肪、皮肤的总产热 [W]
        qcr, qms, qfat, qsk = threg.sum_m(mbase, mwork, mshiv, mnst,)
        qall_default = qcr.sum() + qms.sum() + qfat.sum() + qsk.sum()

        # 当存在能量预算限制时，可能无法完全满足热量需求。此时需要
        # 按照可供能量比例缩放各项代谢产热，以保证整体产热量与实际
        # 可提供的能量一致，同时确保后续的血流量及输出数据与缩放后
        # 的产热保持一致。
        energy_scale = 1.0
        if qall_default > 0:
            energy_scale = metabolic_rate / qall_default
            qcr *= energy_scale
            qms *= energy_scale
            qfat *= energy_scale
            qsk *= energy_scale
            qall = metabolic_rate  # 使用计算得到的代谢率作为总产热
        else:
            qall = metabolic_rate

        if not np.isclose(energy_scale, 1.0):
            mwork *= energy_scale
            mshiv *= energy_scale
            mnst *= energy_scale
            mbase = tuple(layer * energy_scale for layer in mbase)

        #------------------------------------------------------------------
        # 其他计算
        #------------------------------------------------------------------
        # 核心、肌肉、脂肪的血流量 [L/h]
        bf_cr, bf_ms, bf_fat = threg.crmsfat_bloodflow(mwork, mshiv,
            self._height, self._weight, self._bsa_equation, self._age, self._ci)

        # 呼吸散热
        p_a = threg.antoine(self._ta)*self._rh/100                              # 计算水蒸气压
        res_sh, res_lh = threg.resp_heatloss(self._ta[0], p_a[0], qall)         # 计算呼吸显热和潜热损失

        # 显热损失 [W]
        shlsk = (tsk - to) / r_t * self._bsa                                    # 皮肤显热损失

        # 心输出量 [L/h]
        co = threg.sum_bf(
                bf_cr, bf_ms, bf_fat, bf_sk, bf_ava_hand, bf_ava_foot)          # 总血流量（心输出量）

        # 蒸发导致的体重损失率 [g/sec]
        wlesk = (e_sweat + 0.06*e_max) / 2418                                   # 皮肤蒸发导致的体重损失
        wleres = res_lh / 2418                                                  # 呼吸蒸发导致的体重损失

        #------------------------------------------------------------------
        # 矩阵计算
        #------------------------------------------------------------------
        # 矩阵A
        # (83, 83,) 数组     表示血流量
        bf_art, bf_vein = matrix.vessel_bloodflow(
                bf_cr, bf_ms, bf_fat, bf_sk, bf_ava_hand, bf_ava_foot
                )
        # 局部血流量矩阵
        bf_local = matrix.localarr(
                bf_cr, bf_ms, bf_fat, bf_sk, bf_ava_hand, bf_ava_foot
                )
        # 全身血流量矩阵
        bf_whole = matrix.wholebody(
                bf_art, bf_vein, bf_ava_hand, bf_ava_foot
                )
        # 血流量矩阵初始化
        arr_bf = np.zeros((NUM_NODES,NUM_NODES))
        arr_bf += bf_local                          # 加入局部血流量
        arr_bf += bf_whole                          # 加入全身血流量

        arr_bf /= self._cap.reshape((NUM_NODES,1)) # 单位从[W/K]转换为[/sec]
        arr_bf *= dtime # 单位从[/sec]转换为[-]

        arr_cdt = self._cdt.copy()
        arr_cdt /= self._cap.reshape((NUM_NODES,1)) # 单位从[W/K]转换为[/sec]
        arr_cdt *= dtime # 单位从[/sec]转换为[-]

        arrB = np.zeros(NUM_NODES)
        arrB[INDEX["skin"]] += 1/r_t*self._bsa
        arrB /= self._cap # 单位从[W/K]转换为[/sec]
        arrB *= dtime # 单位从[/sec]转换为[-]

        arrA_tria = -(arr_cdt + arr_bf)

        arrA_dia = arr_cdt + arr_bf
        arrA_dia = arrA_dia.sum(axis=1) + arrB
        arrA_dia = np.diag(arrA_dia)
        arrA_dia += np.eye(NUM_NODES)

        arrA = arrA_tria + arrA_dia
        arrA_inv = np.linalg.inv(arrA)

        # 矩阵Q [W] / [J/K] * [sec] = [-]
        # 产热项
        arrQ = np.zeros(NUM_NODES)
        arrQ[INDEX["core"]] += qcr                              # 核心产热
        arrQ[INDEX["muscle"]] += qms[VINDEX["muscle"]]          # 肌肉产热
        arrQ[INDEX["fat"]] += qfat[VINDEX["fat"]]               # 脂肪产热
        arrQ[INDEX["skin"]] += qsk                              # 皮肤产热

        # 呼吸项 [W]
        arrQ[INDEX["core"][2]] -= res_sh + res_lh # 胸腔核心减去呼吸总散热

        # 出汗项 [W]
        arrQ[INDEX["skin"]] -= e_sk                             # 皮肤节点减去皮肤蒸发散热

        # 额外热量输入 [W]
        arrQ += self.ex_q.copy()

        arrQ /= self._cap # 单位从[W]/[J/K]转换为[K/sec]
        arrQ *= dtime # 单位从[K/sec]转换为[K]

        # 边界温度矩阵 [°C]
        arr_to = np.zeros(NUM_NODES)
        arr_to[INDEX["skin"]] += to

        # 整体计算
        arr = self._bodytemp + arrB * arr_to + arrQ

        #------------------------------------------------------------------
        # 新的体温 [°C]
        #------------------------------------------------------------------
        self._bodytemp = np.dot(arrA_inv, arr)

        #------------------------------------------------------------------
        # 输出参数
        #------------------------------------------------------------------
        dictout = {}
        if output:  # 默认输出
            dictout["CycleTime"] = self._cycle  # 循环次数
            dictout["ModTime"] = self._t  # 模拟时间
            dictout["dt"] = dtime  # 时间步长
            dictout["TskMean"] = self.TskMean  # 平均皮肤温度
            dictout["Tsk"] = self.Tsk  # 各部位皮肤温度
            dictout["Tcr"] = self.Tcr  # 各部位核心温度
            dictout["WetMean"] = np.average(wet, weights=_BSAst)  # 平均皮肤湿润度
            dictout["Wet"] = wet  # 各部位皮肤湿润度
            dictout["Wle"] = (wlesk.sum() + wleres)  # 总水分损失
            dictout["CO"] = co  # 心输出量
            dictout["Met"] = qall  # 总代谢率（由代谢率计算）
            dictout["RES"] = res_sh + res_lh  # 总呼吸散热
            dictout["THLsk"] = shlsk + e_sk  # 总皮肤散热


        detailout = {}
        if self._ex_output and output:  # 若需要额外输出
            detailout["Name"] = self.model_name  # 模型名称
            detailout["Height"] = self._height  # 身高
            detailout["Weight"] = self._weight  # 体重
            detailout["BSA"] = self._bsa  # 体表面积
            detailout["Fat"] = self._fat  # 体脂率
            detailout["Sex"] = self._sex  # 性别
            detailout["Age"] = self._age  # 年龄
            detailout["Setptcr"] = setpt_cr  # 核心设定温度
            detailout["Setptsk"] = setpt_sk  # 皮肤设定温度
            detailout["Tcb"] = self.Tcb  # 核心体温
            detailout["Tar"] = self.Tar  # 动脉温度
            detailout["Tve"] = self.Tve  # 静脉温度
            detailout["Tsve"] = self.Tsve  # 浅静脉温度
            detailout["Tms"] = self.Tms  # 肌肉温度
            detailout["Tfat"] = self.Tfat  # 脂肪温度
            detailout["To"] = to  # 操作温度
            detailout["Rt"] = r_t  # 干热阻
            detailout["Ret"] = (r_et * 1000).copy()  # 湿热阻 [Pa·m2/W]
            detailout["Ta"] = self._ta.copy()  # 空气温度
            detailout["Tr"] = self._tr.copy()  # 辐射温度
            detailout["RH"] = self._rh.copy()  # 相对湿度
            detailout["Va"] = self._va.copy()  # 空气流速
            detailout["PAR"] = self._par  # 身体活动系数
            detailout["Icl"] = self._clo.copy()  # 服装热阻
            detailout["Esk"] = e_sk  # 皮肤蒸发量
            detailout["Emax"] = e_max  # 最大蒸发量
            detailout["Esweat"] = e_sweat  # 出汗量
            detailout["BFcr"] = bf_cr  # 核心血流量
            detailout["BFms"] = bf_ms[VINDEX["muscle"]]  # 肌肉血流量
            detailout["BFfat"] = bf_fat[VINDEX["fat"]]  # 脂肪血流量
            detailout["BFsk"] = bf_sk  # 皮肤血流量
            detailout["BFava_hand"] = bf_ava_hand  # 手AVA血流量
            detailout["BFava_foot"] = bf_ava_foot  # 足AVA血流量
            detailout["Mbasecr"] = mbase[0]  # 核心基础产热
            detailout["Mbasems"] = mbase[1][VINDEX["muscle"]]  # 肌肉基础产热
            detailout["Mbasefat"] = mbase[2][VINDEX["fat"]]  # 脂肪基础产热
            detailout["Mbasesk"] = mbase[3]  # 皮肤基础产热
            detailout["Mwork"] = mwork  # 工作产热
            detailout["Mshiv"] = mshiv  # 颤抖产热
            detailout["Mnst"] = mnst  # 非颤抖产热
            detailout["Qcr"] = qcr  # 核心总产热
            detailout["Qms"] = qms[VINDEX["muscle"]]  # 肌肉总产热
            detailout["Qfat"] = qfat[VINDEX["fat"]]  # 脂肪总产热
            detailout["Qsk"] = qsk  # 皮肤总产热
            detailout["WeightLoss"] = total_weight_loss  # 将体重损失添加到输出表格
            detailout["MetabolicRateDemand"] = metabolic_demand  # 原始代谢需求
            detailout["MetabolicRate"] = metabolic_rate  # 能量约束后的实际代谢率
            detailout["EnergyStore"] = self.energy_store_kcal  # 当前可用能量储备
            detailout["EnergyDeficit"] = self.energy_deficit_kcal  # 本步未满足的能量需求
            detailout["EnergySupplyRatio"] = self._energy_supply_ratio  # 供能满足比
            detailout["EnergyPendingIntake"] = self._energy_pending_absorption / KCAL_TO_J  # 尚未吸收的饮食能量
            dictout["TotalWeightLoss"] = self.total_weight_loss  # 输出累计体重损失
            dictout["SHLsk"] = shlsk  # 皮肤显热损失
            dictout["LHLsk"] = e_sk  # 皮肤潜热损失
            dictout["RESsh"] = res_sh  # 呼吸显热损失
            dictout["RESlh"] = res_lh  # 呼吸潜热损失

        if self._ex_output == "all":    # 若输出所有参数
            dictout.update(detailout)   # 合并详细参数
        elif isinstance(self._ex_output, list):  # 若输出指定参数列表
            outkeys = detailout.keys()  # 详细参数的键
            for key in self._ex_output: # 遍历指定参数
                if key in outkeys:      # 若参数存在
                    dictout[key] = detailout[key]   # 添加到输出
        return dictout

    def dict_results(self):
        """
        以字典形式获取结果（可转换为pandas.DataFrame）
        Returns
        -------
        结果字典
        """
        if not self._history:       # 若历史记录为空
            print("模型无数据。")
            return None

        def check_word_contain(word, *args):
            """
            检查单词是否包含指定子串
            """
            boolfilter = False
            for arg in args:
                if arg in word:
                    boolfilter = True
            return boolfilter

        # 设置列标题
        # 若值为可迭代对象，添加身体部位名称作为后缀
        # 若值为非迭代的单一值，转换为可迭代对象
        key2keys = {}  # 键映射
        for key, value in self._history[0].items():
            try:
                length = len(value)  # 获取值的长度
                if isinstance(value, str):  # 若为字符串（虽可迭代但特殊处理）
                    keys = [key]  # 不添加后缀
                elif check_word_contain(key, "sve", "sfv", "superficialvein"):  # 浅静脉相关参数
                    keys = [key + BODY_NAMES[i] for i in VINDEX["sfvein"]]  # 添加对应身体部位后缀
                elif check_word_contain(key, "ms", "muscle"):  # 肌肉相关参数
                    keys = [key + BODY_NAMES[i] for i in VINDEX["muscle"]]  # 添加对应身体部位后缀
                elif check_word_contain(key, "fat"):  # 脂肪相关参数
                    keys = [key + BODY_NAMES[i] for i in VINDEX["fat"]]  # 添加对应身体部位后缀
                elif length == 17:  # 若为17个值（对应17个身体部位）
                    keys = [key + bn for bn in BODY_NAMES]  # 添加身体部位名称后缀
                else:  # 其他长度的可迭代对象
                    keys = [key + BODY_NAMES[i] for i in range(length)]  # 添加索引后缀
            except TypeError:  # 若值不可迭代（单一值）
                keys = [key]  # 转换为单元素列表
            key2keys.update({key: keys})  # 存储映射

        data = []
        for i, dictout in enumerate(self._history):  # 遍历历史记录
            row = {}
            for key, value in dictout.items():  # 遍历每条记录的键值对
                keys = key2keys[key]  # 获取映射的列名
                if len(keys) == 1:
                    values = [value]  # 单一值转换为列表
                else:
                    values = value  # 多值直接使用
                row.update(dict(zip(keys, values)))  # 添加到行数据
            data.append(row)  # 存储行数据
        # 转换为按列存储的字典
        outdict = dict(zip(data[0].keys(), [[] for i in range(len(data[0].keys()))]))
        for row in data:
            for k in data[0].keys():
                outdict[k].append(row[k])  # 按列收集数据
        return outdict

    # 在JOS3类中，确保代谢率计算方法正确接受模型实例的属性
    def calculate_metabolic_rate(self):
        """
        根据体重、负载、行军速度、坡度与积雪条件计算代谢率。

        Returns
        -------
        float
            代谢率 P，单位为瓦特 [W]。
        """

        W = float(getattr(self, "_weight", 0.0))
        if W <= 0:
            return 0.0

        L = float(getattr(self, "load_mass", 0.0) or 0.0)
        v = float(getattr(self, "march_speed", 0.0) or 0.0)
        G = float(getattr(self, "slope", 0.0) or 0.0)
        snow_thickness_cm = float(getattr(self, "snow_depth", 0.0) or 0.0)

        # 初始雪密度 [Mg/m^3]
        p0 = 0.3
        # 下沉深度 z [cm]
        z = snow_thickness_cm * (1 - p0 / 0.3096)
        z = max(z, 0.0)
        # 地形系数 K
        K = 0.0005 * z ** 3 + 0.0005 * z ** 2 + 0.1072 * z + 1.2604

        # 计算代谢率 P
        P_1 = (
            1.5 * W
            + 2.0 * (W + L) * (L / W) ** 2
            + K * (W + L) * (1.5 * v ** 2 + 0.35 * v * G)
        )

        P = P_1 * 0.7


        return max(P, 0.0)

    # ------------------------------------------------------------------
    # 能量预算与约束
    # ------------------------------------------------------------------
    def _estimate_neutral_daily_energy_intake(self):
        """Estimate a default daily energy intake that balances basal needs.
        估算平衡基础需求的每日能量摄入量
        """

        bmr_watts = threg.basal_met(
            self._height,
            self._weight,
            self._age,
            self._sex,
        )
        if not np.isfinite(bmr_watts) or bmr_watts <= 0:
            return 2000.0
        #每日能量摄入估算   活动水平*1.4
        neutral_watts = bmr_watts * 1.40  # assume a light-to-moderate activity level
        neutral_kcal = neutral_watts * SECONDS_PER_DAY / KCAL_TO_J
        return float(max(neutral_kcal, 00.0))

    # ------------------------------------------------------------------
    # 能量预算与约束
    # ------------------------------------------------------------------
    def _coerce_meal_time_seconds(self, value):
        """Convert a meal time specification to seconds within a day.
        将用餐时间规格转换为一天内的秒数
        """

        if value is None:
            return None
        if isinstance(value, dt.time):
            return (
                value.hour * 3600.0
                + value.minute * 60.0
                + value.second
                + value.microsecond / 1e6
            )
        if isinstance(value, dt.timedelta):
            total = value.total_seconds()
            if total < 0:
                return None
            return total % SECONDS_PER_DAY
        if isinstance(value, dt.datetime):
            return self._coerce_meal_time_seconds(value.time())
        if isinstance(value, str):
            for fmt in ("%H:%M:%S", "%H:%M"):
                try:
                    parsed = dt.datetime.strptime(value, fmt)
                except ValueError:
                    continue
                else:
                    return self._coerce_meal_time_seconds(parsed.time())
            return None
        if isinstance(value, (int, float)):
            if value < 0:
                return None
            if value <= 24:
                return (value * 3600.0) % SECONDS_PER_DAY
            return value % SECONDS_PER_DAY
        return None

    def _set_meal_schedule(self, schedule):
        """Register meal times and their relative energy fractions.
        记录进餐时间及其相对能量占比
        """

        times = []
        weights = []
        if schedule is not None:
            for entry in schedule:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    continue
                raw_time, raw_weight = entry
                time_sec = self._coerce_meal_time_seconds(raw_time)
                try:
                    weight = float(raw_weight)
                except (TypeError, ValueError):
                    continue
                if time_sec is None or weight <= 0:
                    continue
                times.append(time_sec)
                weights.append(weight)

        if not times:
            self._energy_meal_times = np.array([], dtype=float)
            self._energy_meal_fractions = np.array([], dtype=float)
            self._energy_meal_energy_joule = np.array([], dtype=float)
            return

        order = np.argsort(times)
        times = np.asarray(times, dtype=float)[order] % SECONDS_PER_DAY
        weights = np.asarray(weights, dtype=float)[order]
        total = weights.sum()
        if total <= 0:
            weights = np.full_like(weights, 1.0 / len(weights))
        else:
            weights = weights / total

        self._energy_meal_times = times
        self._energy_meal_fractions = weights
        self._refresh_meal_allocations()
        self._energy_absorption_events = []
        self._energy_pending_absorption = 0.0

    def _refresh_meal_allocations(self):
        """Update cached Joule allocations for each configured meal.
        更新每个配置餐点的缓存焦耳分配值
        """

        if not isinstance(self._energy_meal_fractions, np.ndarray):
            self._energy_meal_fractions = np.array([], dtype=float)

        fractions = self._energy_meal_fractions
        if fractions.size == 0:
            self._energy_meal_energy_joule = np.array([], dtype=float)
            return

        total = fractions.sum()
        if total <= 0:
            fractions = np.full_like(fractions, 1.0 / fractions.size)
        else:
            fractions = fractions / total
        self._energy_meal_fractions = fractions

        daily_joule = getattr(self, "_daily_energy_intake_joule", None)
        if daily_joule is None:
            daily_joule = self._daily_energy_intake_kcal * KCAL_TO_J
        self._energy_meal_energy_joule = fractions * daily_joule

    def configure_meal_schedule(self, schedule):
        """Public helper to customise the meal intake schedule.

        Parameters
        ----------
        schedule : sequence of tuple
            Each element should be ``(time_of_day, weight)`` where
            ``time_of_day`` can be provided in hours, seconds, ``datetime``/
            ``time`` objects, or strings such as ``"08:00"``. ``weight`` may be
            any non-negative number; values are normalised so the weights sum to
            one across all provided meals.
        """

        self._set_meal_schedule(schedule)
        self._refresh_meal_allocations()

    def _update_energy_budget_bounds(self, initial_store_kcal=None):
        """Update cached Joule values for the internal energy budget."""

        self._daily_energy_intake_kcal = max(float(self._daily_energy_intake_kcal), 0.0)
        self._energy_store_min_kcal = max(float(self._energy_store_min_kcal), 0.0)
        self._energy_store_max_kcal = max(float(self._energy_store_max_kcal), self._energy_store_min_kcal)

        self._daily_energy_intake_joule = self._daily_energy_intake_kcal * KCAL_TO_J
        self._energy_store_min_joule = self._energy_store_min_kcal * KCAL_TO_J
        self._energy_store_max_joule = self._energy_store_max_kcal * KCAL_TO_J
        self._refresh_meal_allocations()

        if initial_store_kcal is None:
            if self._energy_store_joule is None:
                current_store_kcal = self._daily_energy_intake_kcal
            else:
                current_store_kcal = self._energy_store_joule / KCAL_TO_J
        else:
            current_store_kcal = float(initial_store_kcal)

        clipped_store_kcal = min(
            max(current_store_kcal, self._energy_store_min_kcal),
            self._energy_store_max_kcal,
        )
        self._energy_store_joule = clipped_store_kcal * KCAL_TO_J
        self._refresh_meal_allocations()
        self._energy_absorption_events = []
        self._energy_pending_absorption = 0.0

    def configure_energy_budget(
        self,
        daily_intake_kcal=None,
        store_max_kcal=None,
        store_min_kcal=None,
        initial_store_kcal=None,
        meal_schedule=None,
        absorption_window_hours=None,
        store_release_time_constant=None,
        max_time_step_seconds=None,
    ):
        """Configure dietary intake, reserves, and (optionally) meal timing.

        Parameters
        ----------
        daily_intake_kcal : float, optional
            Target dietary energy for an entire day [kcal].
        store_max_kcal : float, optional
            Upper bound of the rapidly accessible energy store [kcal].
        store_min_kcal : float, optional
            Lower bound of the rapidly accessible energy store [kcal].
        initial_store_kcal : float, optional
            Value to initialise (or reinitialise) the energy store [kcal].
        meal_schedule : sequence, optional
            Iterable of ``(time_of_day, weight)`` pairs defining when meals are
            consumed and how much of the daily intake each meal represents. The
            time component accepts hours, seconds, ``datetime.time`` objects or
            ``"HH:MM"``/``"HH:MM:SS"`` strings; weights are normalised to sum to
            one across all provided meals.
        absorption_window_hours : float or datetime.timedelta, optional
            Duration over which each meal is absorbed and becomes available to
            the energy store. Provide hours as a float or ``datetime``
            ``timedelta``; defaults to two hours if unspecified.
        store_release_time_constant : float, optional
            Characteristic time constant [seconds] limiting the maximum rate
            at which energy stored above the reserve floor may be mobilised to
            satisfy discretionary metabolic demand.
        max_time_step_seconds : float, optional
            Maximum sub-step duration [seconds] used when integrating the
            energy budget. A smaller value yields smoother energy mobilisation
            and temperature trajectories at the cost of extra computations.
        """

        if daily_intake_kcal is not None:
            self._daily_energy_intake_kcal = float(daily_intake_kcal)
        if store_max_kcal is not None:
            self._energy_store_max_kcal = float(store_max_kcal)
        if store_min_kcal is not None:
            self._energy_store_min_kcal = float(store_min_kcal)
        if meal_schedule is not None:
            self._set_meal_schedule(meal_schedule)
            if absorption_window_hours is not None:
                if isinstance(absorption_window_hours, dt.timedelta):
                    duration = absorption_window_hours.total_seconds()
                else:
                    duration = float(absorption_window_hours) * 3600.0
                self._energy_absorption_duration = max(float(duration), 0.0)
                self._energy_absorption_events = []
                self._energy_pending_absorption = 0.0
        if store_release_time_constant is not None:
            self._energy_store_release_time_constant = max(
                float(store_release_time_constant), 0.0
            )
        if max_time_step_seconds is not None:
            self._energy_budget_max_time_step = max(float(max_time_step_seconds), 0.0)
        self._energy_budget_enabled = True
        self._update_energy_budget_bounds(initial_store_kcal=initial_store_kcal)

        def reset_energy_store(self, initial_kcal=None):
            """Reset the rapidly accessible energy store to a chosen level."""

            if initial_kcal is None:
                initial_kcal = self._daily_energy_intake_kcal
            self._energy_time_of_day = 0.0
            self._energy_absorption_events = []
            self._energy_pending_absorption = 0.0
            self._update_energy_budget_bounds(initial_store_kcal=initial_kcal)

        def disable_energy_budget(self):
            """Disable metabolic scaling so demand is always met."""

            self._energy_budget_enabled = False
            self._energy_deficit_joule = 0.0
            self._energy_supply_ratio = 1.0
            self._energy_store_release_time_constant = 600.0
            self._energy_budget_max_time_step = 60.0
            self._last_intake_energy = 0.0
            self._last_permitted_energy = 0.0
            self._last_actual_energy = 0.0
            self._last_required_energy = 0.0
            self._last_time_step = 0.0

    def _calculate_intake_energy(self, dtime):
        """Return the dietary energy entering the system over ``dtime`` seconds."""

        duration = max(float(dtime), 0.0)
        if duration <= 0:
            return 0.0

        if (
            self._energy_meal_times.size == 0
            or getattr(self, "_daily_energy_intake_joule", 0.0) <= 0
        ):
            return (self._daily_energy_intake_kcal * KCAL_TO_J / SECONDS_PER_DAY) * duration

        epsilon = 1e-9
        absorption_events = list(getattr(self, "_energy_absorption_events", []))
        absorption_duration = max(float(self._energy_absorption_duration), 0.0)

        remaining = duration
        current_time = self._energy_time_of_day
        immediate_energy = 0.0

        while remaining > 0:
            day_time = current_time % SECONDS_PER_DAY
            time_left_today = SECONDS_PER_DAY - day_time
            step = min(remaining, time_left_today)
            if step > 0:
                start_day = day_time
                end_day = day_time + step
                mask = (
                    (self._energy_meal_times >= start_day - epsilon)
                    & (self._energy_meal_times < end_day - epsilon)
                )
                if np.any(mask):
                    for idx in np.nonzero(mask)[0]:
                        meal_energy = float(self._energy_meal_energy_joule[idx])
                        if meal_energy <= 0:
                            continue
                        if absorption_duration <= epsilon:
                            immediate_energy += meal_energy
                        else:
                            absorption_events.append([
                                absorption_duration,
                                meal_energy,
                            ])
            current_time += step
            remaining -= step

        total_intake = immediate_energy
        updated_events = []
        pending_energy = 0.0
        for event in absorption_events:
            if not isinstance(event, (list, tuple)) or len(event) != 2:
                continue
            time_left, energy_left = float(event[0]), float(event[1])
            if time_left <= epsilon or energy_left <= epsilon:
                continue
            consumed_time = min(duration, time_left)
            fraction = consumed_time / time_left
            released = energy_left * fraction
            total_intake += released
            remaining_time = time_left - consumed_time
            remaining_energy = energy_left - released
            if remaining_time > epsilon and remaining_energy > epsilon:
                updated_events.append([remaining_time, remaining_energy])
                pending_energy += remaining_energy
        self._energy_absorption_events = updated_events
        self._energy_pending_absorption = pending_energy

        return total_intake

    def _apply_energy_budget(self, metabolic_rate, dtime):
        """Scale metabolic demand to respect daily intake and reserve limits."""

        if self._energy_store_joule is None:
            self._update_energy_budget_bounds()

        original_rate = max(float(metabolic_rate), 0.0)
        duration = float(dtime)
        basal_rate = threg.basal_met(
            self._height,
            self._weight,
            self._age,
            self._sex,
            self._bmr_equation,
        )
        basal_rate = max(float(basal_rate), 0.0)
        requested_rate = max(original_rate, basal_rate)
        self._metabolic_rate_requested = requested_rate

        if duration <= 0:
            self._energy_deficit_joule = 0.0
            self._energy_supply_ratio = 1.0
            self._last_time_step = 0.0
            return requested_rate

        max_step = getattr(self, "_energy_budget_max_time_step", 0.0)
        if max_step > 0.0 and duration > max_step:
            summary = {
                "actual_energy": 0.0,
                "basal_energy": 0.0,
                "extra_energy": 0.0,
                "store_release_limit": 0.0,
                "store_energy_used": 0.0,
                "intake_surplus_energy": 0.0,
                "intake_energy": 0.0,
                "required_energy": 0.0,
                "permitted_energy": 0.0,
                "deficit_energy": 0.0,
            }
            remaining = duration
            while remaining > 1e-9:
                step = min(max_step, remaining)
                step_result = self._run_energy_budget_step(requested_rate, basal_rate, step)
                for key in summary:
                    summary[key] += step_result[key]
                remaining = max(0.0, remaining - step)
            self._record_energy_budget_summary(duration, summary)
            return summary["actual_energy"] / duration

        step_result = self._run_energy_budget_step(requested_rate, basal_rate, duration)
        self._record_energy_budget_summary(duration, step_result)

        return step_result["actual_energy"] / duration

    def _run_energy_budget_step(self, requested_rate, basal_rate, duration):
        duration = max(float(duration), 0.0)
        if duration <= 0.0:
            return {
                "actual_energy": 0.0,
                "basal_energy": 0.0,
                "extra_energy": 0.0,
                "store_release_limit": 0.0,
                "store_energy_used": 0.0,
                "intake_surplus_energy": 0.0,
                "intake_energy": 0.0,
                "required_energy": 0.0,
                "permitted_energy": 0.0,
                "deficit_energy": 0.0,
            }

        intake_energy = self._calculate_intake_energy(duration)
        basal_required = basal_rate * duration
        basal_required = min(max(float(basal_required), 0.0), requested_rate * duration)
        floor_joule = self._energy_store_min_joule
        store_surplus = max(self._energy_store_joule - floor_joule, 0.0)
        total_available = intake_energy + store_surplus

        if basal_required > total_available and self._energy_store_joule > 0.0:
            floor_joule = 0.0
            store_surplus = max(self._energy_store_joule - floor_joule, 0.0)
            total_available = intake_energy + store_surplus

        intake_for_basal = min(intake_energy, basal_required)
        store_draw_for_basal = min(
            max(basal_required - intake_for_basal, 0.0), store_surplus
        )
        basal_actual = intake_for_basal + store_draw_for_basal

        store_surplus_after_basal = max(store_surplus - store_draw_for_basal, 0.0)
        intake_surplus = max(intake_energy - intake_for_basal, 0.0)

        extra_required_energy = max(requested_rate * duration - basal_required, 0.0)
        release_tau = getattr(self, "_energy_store_release_time_constant", 0.0)
        if release_tau > 0.0 and duration > 0.0:
            release_fraction = 1.0 - math.exp(-duration / release_tau)
            release_fraction = min(max(release_fraction, 0.0), 1.0)
            store_release_limit = store_surplus_after_basal * release_fraction
        else:
            store_release_limit = store_surplus_after_basal

        available_for_extra = max(intake_surplus + store_release_limit, 0.0)
        extra_energy = min(extra_required_energy, available_for_extra)

        intake_energy_for_extra = min(extra_energy, intake_surplus)
        store_energy_for_extra = max(extra_energy - intake_energy_for_extra, 0.0)
        actual_energy = basal_actual + extra_energy
        permitted_energy = min(
            requested_rate * duration, basal_actual + available_for_extra
        )
        permitted_energy = max(permitted_energy, 0.0)
        required_energy = requested_rate * duration
        deficit_energy = max(required_energy - actual_energy, 0.0)

        new_store = self._energy_store_joule + intake_energy - actual_energy
        new_store = max(floor_joule, min(new_store, self._energy_store_max_joule))

        self._energy_store_joule = new_store
        self._energy_time_of_day = (
            self._energy_time_of_day + duration
        ) % SECONDS_PER_DAY

        return {
            "actual_energy": actual_energy,
            "basal_energy": basal_actual,
            "extra_energy": extra_energy,
            "store_release_limit": store_release_limit,
            "store_energy_used": store_draw_for_basal + store_energy_for_extra,
            "intake_surplus_energy": intake_surplus,
            "intake_energy": intake_energy,
            "required_energy": required_energy,
            "permitted_energy": permitted_energy,
            "deficit_energy": deficit_energy,
        }

    def _record_energy_budget_summary(self, duration, summary):
        duration = max(float(duration), 0.0)
        actual_energy = summary.get("actual_energy", 0.0)
        required_energy = summary.get("required_energy", 0.0)
        permitted_energy = summary.get("permitted_energy", 0.0)
        deficit_energy = summary.get("deficit_energy", 0.0)

        self._last_basal_energy = summary.get("basal_energy", 0.0)
        self._last_extra_energy = summary.get("extra_energy", 0.0)
        self._last_store_release_limit = summary.get("store_release_limit", 0.0)
        self._last_store_energy_used = summary.get("store_energy_used", 0.0)
        self._last_intake_surplus_energy = summary.get("intake_surplus_energy", 0.0)
        self._last_intake_energy = summary.get("intake_energy", 0.0)
        self._last_required_energy = required_energy
        self._last_permitted_energy = permitted_energy
        self._last_actual_energy = actual_energy
        self._last_time_step = duration
        self._energy_deficit_joule = deficit_energy
        if required_energy <= 0.0:
            self._energy_supply_ratio = 1.0
        else:
            self._energy_supply_ratio = max(
                min(actual_energy / required_energy, 1.0), 0.0
            )

    # ------------------------------------------------------------------
    # 能量预算公式汇总
    # ------------------------------------------------------------------
    def energy_budget_equations(self):
        """Return the symbolic equations introduced by the energy budget."""

        daily_intake = self._daily_energy_intake_kcal
        store_value = None if self._energy_store_joule is None else self._energy_store_joule
        deficit_value = None if self._energy_deficit_joule is None else self._energy_deficit_joule
        dt_value = self._last_time_step if self._last_time_step > 0 else None
        demand_rate = self._metabolic_rate_requested
        met_rate = demand_rate * self._energy_supply_ratio
        reserve_bounds = (
            getattr(self, "_energy_store_min_joule", None),
            store_value,
            getattr(self, "_energy_store_max_joule", None),
        )
        if dt_value is not None and dt_value > 0:
            average_intake_rate = self._last_intake_energy / dt_value
        else:
            average_intake_rate = None

        meal_entries = []
        if self._energy_meal_times.size and self._energy_meal_fractions.size:
            for time_sec, frac in zip(self._energy_meal_times, self._energy_meal_fractions):
                hours = int(time_sec // 3600)
                minutes = int((time_sec % 3600) // 60)
                seconds = int(round(time_sec % 60))
                time_label = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
                meal_entries.append(
                    {
                        "time": time_label,
                        "fraction": frac,
                        "energy_J": frac * getattr(
                            self,
                            "_daily_energy_intake_joule",
                            daily_intake * KCAL_TO_J,
                        ),
                    }
                )

        return {
            "intake_rate": {
                "formula": (
                    r"\dot{E}_{\text{intake}}(t) = \frac{E_{\text{daily}}}{T_{\text{abs}}}"
                    r" \sum_i f_i\,u(t - \tau_i)\,u(\tau_i + T_{\text{abs}} - t)"
                ),
                "description": "餐食在吸收窗口内匀速释放到能量库的摄入率。",
                "value": average_intake_rate,
                "unit": "J/s",
            },
            "intake_energy_step": {
                "formula": (
                    r"E_{\text{intake}}^{\Delta t} = \int_{t}^{t+\Delta t} \dot{E}_{\text{intake}}(\tau)\,d\tau"
                ),
                "description": "时间步内吸收进快速能量库的饮食能量。",
                "value": self._last_intake_energy,
                "unit": "J",
            },
            "store_update": {
                "formula": (
                    r"E_{t+\Delta t} = \min\Big( E_{\max},\max\big(E_{\min},"
                    r"\,E_t + (E_{\text{intake}}^{\Delta t} - E_{\text{met}}^{\Delta t})\big)\Big)"
                ),
                "description": "能量库随时间步的更新（采用步进能量而非连续速率）。",
                "value": store_value,
                "unit": "J",
            },
            "supply_ratio": {
                "formula": (
                    r"\gamma = \frac{\dot{E}_{\text{met}}}{\dot{E}_{\text{demand}}}"
                    r" = \min\Big(1,\,\frac{E_{\text{basal}}^{\Delta t} +"
                    r" E_{\text{extra,intake}}^{\Delta t} +"
                    r" E_{\text{extra,store}}^{\Delta t}}{E_{\text{demand}}^{\Delta t}}\Big)"
                ),
                "description": (
                    "可满足的代谢需求比例；先保障基础代谢，再用吸收盈余与"
                    "受释放时间常数限制的储备能量去满足额外需求。"
                ),
                "description": "可满足的代谢需求比例。",
                "value": self._energy_supply_ratio,
                "unit": "-",
            },
            "deficit": {
                "formula": (
                    r"\Delta E_{\text{deficit}} = \max\big(0,\,",
                    r"E_{\text{demand}}^{\Delta t} - (E_{\text{basal}}^{\Delta t} +"
                    r" E_{\text{extra,intake}}^{\Delta t} +"
                    r" E_{\text{extra,store}}^{\Delta t})\big)"
                ),
                "description": "时间步内未被满足的能量需求。",
                "value": deficit_value,
                "unit": "J",
            },
            "metabolic_output": {
                "formula": (
                    r"\dot{E}_{\text{met}} = \gamma \cdot \dot{E}_{\text{demand}}",
                ),
                "description": "缩放后的实际代谢/产热输出。",
                "value": met_rate,
                "unit": "W",
            },
            "permitted_energy": {
                "formula": (
                    r"E_{\text{supplied}}^{\Delta t} = \min\Big(E_{\text{demand}}^{\Delta t},\,",
                    r"E_{\text{basal}}^{\Delta t} + E_{\text{extra,intake}}^{\Delta t} +"
                    r" E_{\text{extra,store}}^{\Delta t}\Big)"
                ),
                "description": "时间步内可调配的最大能量。",
                "value": None if dt_value is None else self._last_permitted_energy,
                "unit": "J",
            },
            "basal_energy_step": {
                "formula": r"E_{\text{basal}}^{\Delta t}",
                "description": "本时间步保障基础代谢所使用的能量。",
                "value": self._last_basal_energy,
                "unit": "J",
            },
            "extra_energy_step": {
                "formula": (
                    r"E_{\text{extra,intake}}^{\Delta t} + E_{\text{extra,store}}^{\Delta t}"
                ),
                "description": "本时间步为额外代谢需求提供的能量（吸收盈余+储备释放）。",
                "value": self._last_extra_energy,
                "unit": "J",
            },
            "store_release_limit": {
                "formula": r"E_{\text{extra,store}}^{\Delta t,\max}",
                "description": "受释放时间常数限制，本步最多可从储备调出的能量。",
                "value": self._last_store_release_limit,
                "unit": "J",
            },
            "store_energy_used": {
                "formula": r"E_{\text{store}\to\text{met}}^{\Delta t}",
                "description": "本步实际从储备动员的能量（含基础代谢与额外需求）。",
                "value": self._last_store_energy_used,
                "unit": "J",
            },
            "intake_surplus_energy": {
                "formula": r"E_{\text{extra,intake}}^{\Delta t}",
                "description": "在满足基础代谢后，本步饮食吸收剩余可用于额外需求的能量。",
                "value": self._last_intake_surplus_energy,
                "unit": "J",
            },
            "release_time_constant": {
                "formula": r"\tau_{\text{release}}",
                "description": "储备能量释放的时间常数。",
                "value": self._energy_store_release_time_constant,
                "unit": "s",
            },
            "budget_time_step_limit": {
                "formula": r"\Delta t_{\text{budget}}^{\max}",
                "description": "能量预算积分时允许的最大子步长。",
                "value": self._energy_budget_max_time_step,
                "unit": "s",
            },
            "pending_absorption": {
                "formula": r"E_{\text{pending}} = \sum_j E_{j,\text{rem}}",
                "description": "尚未被吸收进快速能量库的餐食能量。",
                "value": self._energy_pending_absorption,
                "unit": "J",
            },
            "absorption_window": {
                "formula": r"T_{\text{abs}}",
                "description": "单次餐食释放能量所跨越的吸收窗口长度。",
                "value": self._energy_absorption_duration,
                "unit": "s",
            },
            "meal_schedule": {
                "formula": r"\sum_i f_i = 1,\; \tau_i \in [0, 24\,\text{h})",
                "description": "每日餐次分布（时间点与能量份额）。",
                "value": meal_entries if meal_entries else None,
                "unit": "-",
            },
            "time_step": {
                "formula": r"\Delta t",
                "description": "最近一次应用约束的时间步长度。",
                "value": dt_value,
                "unit": "s",
            },
            "reserve_bounds": {
                "formula": r"E_{\min} \leq E_t \leq E_{\max}",
                "description": "能量储备被限制在最小与最大可用范围之间。",
                "value": reserve_bounds,
                "unit": "J",
            },
        }

    def to_csv(self, path=None, folder=None, unit=True, meaning=True):
        """
        将结果导出为csv格式。

        参数
        ----------
        path : str, 可选
            输出路径。若不使用默认文件名，可指定名称。
            默认值为None。
        folder : str, 可选
            输出文件夹。若使用含当前时间的默认文件名，
            仅需设置文件夹路径。
            默认值为None。
        unit : bool, 可选
            在csv文件中写入单位。默认值为True。
        meaning : bool, 可选
            在csv文件中写入参数含义。默认值为True。


        示例
        ----------
        >>> import jos3
        >>> model = jos3.JOS3()
        >>> model.simulate(60)
        >>> model.to_csv(folder="C:/Users/takahashi/desktop")
        """

        if path is None:
            nowtime = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            path = "{}_{}.csv".format(self.model_name, nowtime)
            if folder:
                os.makedirs(folder, exist_ok=True)
                path = folder + os.sep + path
        elif not ((path[-4:] == ".csv") or (path[-4:] == ".txt")):
            path += ".csv"
        dictout = self.dict_results()

        columns = [k for k in dictout.keys()]
        units = []
        meanings = []
        for col in columns:
            param, rbn = remove_bodyname(col)
            if param in ALL_OUT_PARAMS:
                u = ALL_OUT_PARAMS[param]["unit"]
                units.append(u)

                m = ALL_OUT_PARAMS[param]["meaning"]
                if rbn:
                    meanings.append(m.replace("身体部位", rbn))
                else:
                    meanings.append(m)
            else:
                units.append("")
                meanings.append("")

        with open(path, "wt", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(list(columns))
            if unit: writer.writerow(units)
            if meaning: writer.writerow(meanings)
            for i in range(len(dictout["CycleTime"])):
                row = []
                for k in columns:
                    row.append(dictout[k][i])
                writer.writerow(row)


    #--------------------------------------------------------------------------
    # 设置器
    #--------------------------------------------------------------------------
    def _set_ex_q(self, tissue, value):
        """
        按组织名称设置额外热量输入。

        参数
        ----------
        tissue : str
            组织名称。"core", "skin", 或 "artery"等。若要设置头部肌肉和其他部位的核心，可设为"all_muscle"。
        value : int, float, array
            热量输入 [W]

        返回
        -------
        array
            模型的额外热量输入
        """
        self.ex_q[INDEX[tissue]] = value
        return self.ex_q


    #--------------------------------------------------------------------------
    # 设置器与获取器
    #--------------------------------------------------------------------------
    @property
    def Ta(self):
        """
        Getter

        Returns
        -------
        Ta : numpy.ndarray (17,)
            Air temperature [oC].
        """
        return self._ta
    @Ta.setter
    def Ta(self, inp):
        self._ta = _to17array(inp)

    @property
    def Iret(self):
        return None if self._ret is None else self._ret.copy()

    @Iret.setter
    def Iret(self, inp):
        if inp is None:
            self._ret = None
        else:
            array = self._prepare_clothing_array(inp, self._bsa).astype(float, copy=False)
            self._ret = array

    @property
    def Tr(self):
        """
        Getter

        Returns
        -------
        Tr : numpy.ndarray (17,)
            Mean radiant temperature [oC].
        """
        return self._tr
    @Tr.setter
    def Tr(self, inp):
        self._tr = _to17array(inp)


    @property
    def To(self):
        """
        Getter

        Returns
        -------
        To : numpy.ndarray (17,)
            Operative temperature [oC].
        """
        hc = threg.fixed_hc(threg.conv_coef(self._posture, self._va, self._ta, self.Tsk,), self._va)
        hr = threg.fixed_hr(threg.rad_coef(self._posture,))
        to = threg.operative_temp(self._ta, self._tr, hc, hr,)
        return to
    @To.setter
    def To(self, inp):
        self._ta = _to17array(inp)
        self._tr = _to17array(inp)

    @property
    def RH(self):
        """
        Getter

        Returns
        -------
        RH : numpy.ndarray (17,)
            Relative humidity [%].
        """
        return self._rh
    @RH.setter
    def RH(self, inp):
        self._rh = _to17array(inp)

    # 🔸 新增clo属性，作为Icl的别名，便于使用
    @property
    def clo(self):
        """服装热阻 (clo)，whole_body值分配后的结果。等价于 Icl 属性。"""
        return self.Icl  # 返回_Icl数组
    @clo.setter
    def clo(self, value):
        # 设置clo时实际上调用Icl的setter，以触发自动分配
        self.Icl = value


    @property
    def Va(self):
        """
        Getter

        Returns
        -------
        Va : numpy.ndarray (17,)
            Air velocity [m/s].
        """
        return self._va
    @Va.setter
    def Va(self, inp):
        self._va = _to17array(inp)

    @property
    def posture(self):
        """
        Getter

        Returns
        -------
        posture : str
            Current JOS3 posture.
        """
        return self._posture
    @posture.setter
    def posture(self, inp):
        if inp == 0:
            self._posture = "standing"
        elif inp == 1:
            self._posture = "sitting"
        elif inp == 2:
            self._posture = "lying"
        elif type(inp) == str:
            if inp.lower() == "standing":
                self._posture = "standing"
            elif inp.lower() in ["sitting", "sedentary"]:
                self._posture = "sitting"
            elif inp.lower() in ["lying", "supine"]:
                self._posture = "lying"
        else:
            self._posture = "standing"
            print('posture must be 0="standing", 1="sitting" or 2="lying".')
            print('posture was set "standing".')



    @propert
    def Icl(self):
        """
        Getter
        Returns
        -------
        Icl : numpy.ndarray (17,)
            Clothing insulation [clo].
        """
        return self._clo

    @Icl.setter
    def Icl(self, inp):
        self._clo = self._prepare_clothing_array(inp, self._bsa)

    @staticmethod
    def _prepare_clothing_array(inp, areas):
        """Convert clothing insulation input to a 17-element array.

        The helper gracefully accepts scalar, one-element and full-length
        sequences.  When a single whole-body value is provided, it
        distributes the insulation proportionally across the body surface
        areas while preserving the specified whole-body insulation as the
        area-weighted average.
        Parameters
        ----------
        inp : int, float, ndarray, list
            Clothing insulation input provided by the caller.
        areas : array-like
            Local body surface areas [m2] used for distributing a whole-body
            insulation value.

        Returns
        -------
        numpy.ndarray
            Array of length 17 containing local clothing insulation values.
        """

        area_array = np.asarray(areas, dtype=float).reshape(-1)

        def _distribute_scalar(value):
            segments = int(area_array.size) if area_array.size else len(BODY_NAMES)
            baseline = np.full(segments, float(value), dtype=float)

            if not area_array.size:
                return baseline

            positive = np.isfinite(area_array) & (area_array > 0.0)
            positive_count = int(np.count_nonzero(positive))
            if positive_count == 0:
                return baseline

            total_area = float(area_array[positive].sum())
            if total_area <= 0.0:
                return baseline

            fractions = area_array[positive] / total_area
            scale = float(value) * positive_count
            baseline[positive] = scale * fractions
            return baseline

        if np.isscalar(inp):
            return _distribute_scalar(inp)

        try:
            arr = np.asarray(inp, dtype=float).reshape(-1)
        except Exception:
            return _distribute_scalar(inp)

        if arr.size == 0:
            return _distribute_scalar(0.0)
        if arr.size == area_array.size:
            return arr.copy()
        if arr.size == 1:
            return _distribute_scalar(arr[0])

        return _distribute_scalar(arr[0])


    @property
    def PAR(self):
        """
        Getter

        Returns
        -------
        PAR : float
            Physical activity ratio [-].
            This equals the ratio of metaboric rate to basal metablic rate.
            PAR of sitting quietly is 1.2.
        """
        # 计算代谢率P
        P = self.calculate_metabolic_rate()  # 通过模型实例调用计算方法
        bmr_total = threg.basal_met(
            self._height,
            self._weight,
            self._age,
            self._sex,
            self._bmr_equation,
        )
        if bmr_total <= 0:
            return 1.0
        # 返回代谢率与基础代谢率之比，并确保不低于静息水平
        return max(P / bmr_total, 1.0)

    @PAR.setter
    def PAR(self, inp):
        self._par = inp


    @property
    def bodytemp(self):
        """
        Getter

        Returns
        -------
        bodytemp : numpy.ndarray (85,)
            All segment temperatures of JOS-3
        """
        return self._bodytemp
    @bodytemp.setter
    def bodytemp(self, inp):
        self._bodytemp = inp.copy()

    #--------------------------------------------------------------------------
    # Getter
    #--------------------------------------------------------------------------

    @property
    def BSA(self):
        """
        Getter

        Returns
        -------
        BSA : numpy.ndarray (17,)
            Body surface areas by local body segments [m2].
        """
        return self._bsa.copy()

    @property
    def Rt(self):
        """
        Getter

        Returns
        -------
        Rt : numpy.ndarray (17,)
            Dry heat resistances between the skin and ambience areas by local body segments [K.m2/W].
        """
        hc = threg.fixed_hc(threg.conv_coef(self._posture, self._va, self._ta, self.Tsk,), self._va)
        hr = threg.fixed_hr(threg.rad_coef(self._posture,))
        return threg.dry_r(hc, hr, self._clo)

    @property
    def Ret(self):
        """
        Getter

        Returns
        -------
        Ret : numpy.ndarray (17,)
            Wet (Evaporative) heat resistances between the skin and ambience areas by local body segments [Pa.m2/W].
        """
        hc = threg.fixed_hc(threg.conv_coef(self._posture, self._va, self._ta, self.Tsk, ), self._va)
        return threg.wet_r(
            hc,
            self._clo,
            self._iclo,
            pt=self._atmospheric_pressure,
            ret_cl=self._ret,
        ) * 1000

    @property
    def Wet(self):
        """
        Getter

        Returns
        -------
        Wet : numpy.ndarray (17,)
            Skin wettedness on local body segments [-].
        """
        err_cr = self.Tcr - self.setpt_cr
        err_sk = self.Tsk - self.setpt_sk
        ret_kpa = self.Ret / 1000.0
        wet, *_ = threg.evaporation(err_cr, err_sk,
            self._ta, self._rh, ret_kpa, self._bsa_rate, self._age)
        return wet

    @property
    def WetMean(self):
        """
        Getter

        Returns
        -------
        WetMean : float
            Mean skin wettedness of the whole body [-].
        """
        wet = self.Wet
        return np.average(wet, weights=_BSAst)



    @property
    def TskMean(self):
        """
        Getter

        Returns
        -------
        TskMean : float
            Mean skin temperature of the whole body [oC].
        """
        return np.average(self._bodytemp[INDEX["skin"]], weights=_BSAst)

    @property
    def Tsk(self):
        """
        Getter

        Returns
        -------
        Tsk : numpy.ndarray (17,)
            Skin temperatures by the local body segments [oC].
        """
        return self._bodytemp[INDEX["skin"]].copy()

    @property
    def Tcr(self):
        """
        Getter

        Returns
        -------
        Tcr : numpy.ndarray (17,)
            Skin temperatures by the local body segments [oC].
        """
        return self._bodytemp[INDEX["core"]].copy()

    @property
    def Tcb(self):
        """
        Getter

        Returns
        -------
        Tcb : numpy.ndarray (1,)
            Core temperatures by the local body segments [oC].
        """
        return self._bodytemp[0].copy()

    @property
    def Tar(self):
        """
        Getter

        Returns
        -------
        Tar : numpy.ndarray (17,)
            Arterial temperatures by the local body segments [oC].
        """
        return self._bodytemp[INDEX["artery"]].copy()

    @property
    def Tve(self):
        """
        Getter

        Returns
        -------
        Tve : numpy.ndarray (17,)
            Vein temperatures by the local body segments [oC].
        """
        return self._bodytemp[INDEX["vein"]].copy()

    @property
    def Tsve(self):
        """
        Getter

        Returns
        -------
        Tsve : numpy.ndarray (12,)
            Superfical vein temperatures by the local body segments [oC].
        """
        return self._bodytemp[INDEX["sfvein"]].copy()

    @property
    def Tms(self):
        """
        Getter

        Returns
        -------
        Tms : numpy.ndarray (2,)
            Muscle temperatures of Head and Pelvis [oC].
        """
        return self._bodytemp[INDEX["muscle"]].copy()

    @property
    def Tfat(self):
        """
        Getter

        Returns
        -------
        Tfat : numpy.ndarray (2,)
            Fat temperatures of Head and Pelvis  [oC].
        """
        return self._bodytemp[INDEX["fat"]].copy()

    @property
    def bodyname(self):
        """
        Getter

        Returns
        -------
        bodyname : list
            JOS3 body names,
            "Head", "Neck", "Chest", "Back", "Pelvis",
            "LShoulder", "LArm", "LHand",
            "RShoulder", "RArm", "RHand",
            "LThigh", "LLeg", "LFoot",
            "RThigh", "RLeg" and "RFoot".
        """
        body = [
            "Head", "Neck", "Chest", "Back", "Pelvis",
            "LShoulder", "LArm", "LHand",
            "RShoulder", "RArm", "RHand",
            "LThigh", "LLeg", "LFoot",
            "RThigh", "RLeg", "RFoot", ]
        return body

    @property
    def daily_energy_intake(self):
        """Daily dietary energy intake [kcal]."""

        return self._daily_energy_intake_kcal

    @daily_energy_intake.setter
    def daily_energy_intake(self, value):
        self.configure_energy_budget(daily_intake_kcal=value)

    @property
    def energy_store_kcal(self):
        """Current rapidly mobilisable energy store [kcal]."""

        return self._energy_store_joule / KCAL_TO_J

    @property
    def energy_deficit_kcal(self):
        """Unserved metabolic energy demand in the previous step [kcal]."""

        return self._energy_deficit_joule / KCAL_TO_J

    @property
    def energy_pending_intake_kcal(self):
        """Meal energy that remains in the absorption buffer [kcal]."""

        return self._energy_pending_absorption / KCAL_TO_J

    @property
    def energy_supply_ratio(self):
        """Fraction of metabolic demand that could be met by available energy [-]."""

        return self._energy_supply_ratio

    @property
    def results(self):
        return self.dict_results()

    @property
    def BMR(self):
        """
        Getter

        Returns
        -------
        BMR : float
            Basal metabolic rate [W/m2].
        """
        bmr = threg.basal_met(
                self._height, self._weight, self._age,
                self._sex, self._bmr_equation,)
        return bmr / self.BSA.sum()


def _to17array(inp):
    """
    Make ndarray (17,).

    Parameters
    ----------
    inp : int, float, ndarray, list
        Number you make as 17array.

    Returns
    -------
    ndarray
    """
    try:
        if len(inp) == 17:
            array = np.array(inp)
        else:
            first_item = inp[0]
            array = np.ones(17)*first_item
    except:
        array = np.ones(17) * inp
    return array.copy()

    def _prepare_clothing_array(inp, areas):
        """Convert clothing insulation input to a 17-element array.

        When a single whole-body value is provided, distribute it across the
        segments in proportion to body surface area while preserving the
        harmonic-mean relationship that defines whole-body thermal resistance.

        Parameters
        ----------
        inp : int, float, ndarray, list
            Clothing insulation input provided by the caller.
        areas : array-like
            Local body surface areas [m2] used for distributing a whole-body
            insulation value.

        Returns
        -------
        numpy.ndarray
            Array of length 17 containing local clothing insulation values.
        """

        area_array = np.asarray(areas, dtype=float).reshape(-1)

        def _distribute_scalar(value):
            segments = int(area_array.size) if area_array.size else len(BODY_NAMES)
            baseline = np.full(segments, float(value), dtype=float)

            if not area_array.size:
                return baseline

            positive = np.isfinite(area_array) & (area_array > 0.0)
            positive_count = int(np.count_nonzero(positive))
            if positive_count == 0:
                return baseline

            total_area = float(area_array[positive].sum())
            if total_area <= 0.0:
                return baseline

            fractions = area_array[positive] / total_area
            scale = float(value) * positive_count
            baseline[positive] = scale * fractions
            return baseline

        if np.isscalar(inp):
            return _distribute_scalar(inp)

        try:
            arr = np.asarray(inp, dtype=float).reshape(-1)
        except Exception:
            return _distribute_scalar(inp)

        if arr.size == 0:
            return _distribute_scalar(0.0)
        if arr.size == area_array.size:
            return arr.copy()
        if arr.size == 1:
            return _distribute_scalar(arr[0])

        return _distribute_scalar(arr[0])

    if __name__ == "__main__":
        import jos3