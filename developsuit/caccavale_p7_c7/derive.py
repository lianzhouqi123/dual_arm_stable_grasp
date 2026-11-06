"""Phase A: source definitions before constructing any robot candidate."""
import json,shutil,subprocess,zipfile
from .common import *


def main():
    (OUT/'shared_audit').mkdir(parents=True,exist_ok=True)
    before=OUT/'shared_audit/PROTECTED_BEFORE.json'
    if not before.exists():write_json(before,dict(created_at=now(),files=protected(),git_HEAD=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    verify()
    frozen=json.loads((C6/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json').read_text())
    assert sha(C6CODE/'controller.py')==frozen['controller_sha256']['controller.py']
    old=json.loads((C6/'ARTIFACT_SHA256.json').read_text())['files']
    missing=[p for p in old if not (C6/p).is_file()]
    changed=[p for p,h in old.items() if (C6/p).is_file() and sha(C6/p)!=h]
    assert not changed,changed
    write_json(OUT/'shared_audit/C6_AVAILABILITY.json',dict(sealed_files=len(old),present_matching=len(old)-len(missing),missing=missing,changed=changed,
        full_original_ZIP_present=C6.with_suffix('.zip').exists(),actual_local_scientific_directory_used=True,
        no_summary_ZIP_assumed_to_contain_native_states=True))
    # These are required actual inputs, irrespective of optional archive files.
    required=['controller.py','run_short.py','analyze.py']
    for name in required:assert (C6CODE/name).is_file()
    for s in ['S1','S2']:
        for m in ['C0','C1','C3']:
            for name in ['trajectory.npz','initial_mjdata.pkl.gz','initial_controller.pkl.gz','initial_auxiliary.json','command.json']:
                assert (C6/f'short_windows/{s}/{m}/{name}').is_file(),(s,m,name)
    paper=OUT/'shared_audit/paper';paper.mkdir(exist_ok=True)
    shutil.copyfile(PAPER,paper/'Caccavale_2008.pdf')
    subprocess.run(['pdftotext','-layout',str(PAPER),str(paper/'full_text_layout.txt')],check=True)
    for page in ['page-02.png','page-04.png','page-05.png','page-06.png','page-08.png']:
        shutil.copyfile(C6/'shared_audit/paper'/page,paper/page)
    write_json(paper/'SOURCE_INDEX.json',dict(path=str(PAPER.relative_to(ROOT)),sha256=sha(PAPER),pages=11,
        DOI='10.1109/TMECH.2008.2002816',read_full_PDF_previously_and_rechecked_source_definitions=True,
        source_equations=[2,3,4,5,6,14,15,16,17,18,19,20,22,23],authors_actual_software_not_available=True))
    text=r'''# Phase A：从载荷动力学和目标阻抗独立消元

本轮依据主目录11页原PDF，重点复核pp.577–581（含式2、3–6、14–20、22、23）及Section V-A，原页图/全文在shared_audit/paper。先确定变量与坐标，再做消元；不以C6变量名或短窗表现选符号。

## 1. 同一COM点、同一参考坐标

令d表示已规划desired对象COM运动，r表示External输出reference，e表示实际对象。仅在原Section V-A所用“理想内环、reference与实际对象一致”的推导假设下取e=r。所有下列wrench/twist在同一COM点、同一Σr轴表达，不能把EEF点矩直接与COM矩相加。

v=vr^r，u=vd^r，a=dot(vr^r)，b=dot(vd^r)；原式20正文明确DeltaV=u−v、DeltaDotV=b−a。M=diag(mI,J_COM)是物体在共同对象轴的完整质量矩阵，A=diag(alpha_p I,alpha_o I)。本次冻结alpha均1.5，(A−I)M正定可逆；alpha=1时是退化DAE，不能声称同一显式加速度解仍可求。

若以world twist保存状态，B=diag(Rr,Rr)，v=BᵀVworld；其body分量导数a=BᵀAworld−diag(S(omega_r^r),S(omega_r^r))v。desired的b同样使用参考轴转动率，b=BᵀAdworld−Omega u。该坐标连接两边一致；在静止反例中为0，不能解释C6的符号疑点。

he=h为**机器人作用于载荷**、搬到COM的合wrench；原式3由各EEF的robot-on-object接触力矩相加得到。henv=f为**物体作用于环境**，环境作用于物体则为−f。原式2右侧是h−f。载荷静止悬空时h=g，不能将h人为设为0。C(v)v=c，其中C=diag(mS(omega),S(omega)J)，g=[−m g0^r,0]。

式11定义dp=pd−pr；式15–18定义s=hDelta是由该正desired−reference误差产生、指向desired的几何弹性wrench。其力和矩参考点是各阻抗虚拟弹簧reference的原点；External位于对象COM。epsilon为RrᵀRd的四元数向量部转到world，与Kp'/Kp''/Ko'的轴一致；本轮不改变C6的几何刚度实现。

## 2. 先写独立的两个要求

原式2，取理想e=r并统一参考坐标：

\[Ma+c+g=h-f.\tag{D}\]

原式23，并严格采用其“所有displacements等同式20”的desired−reference定义：

\[AM(b-a)+D(u-v)+s=f.\tag{T}\]

由D先解环境wrench：f=h−Ma−c−g，代入T：

\[AMb-AMa+Du-Dv+s=h-Ma-c-g.\]

逐项移项，未改变任何wrench或误差的定义：

\[(A-I)Ma+Dv-s=-h+c+g+AMb+Du.\tag{R}\]

因此在本固定alpha>1下，唯一显式参考加速度为

\[a=[(A-I)M]^{-1}\{-h+c+g+AMb+D(u-v)+s\}.\tag{R-a}\]

这是一套指定D/T定义后的唯一代数解，不是从闭环曲线选择的三个符号。它只恢复External，Internal/CLIK/PID/全部参数不参与消元。

## 3. 与印刷式22逐项比较

原印刷式22在相同定义下是

\[(A-I)Ma+Dv+s=-h-c-g+AMb+Du.\tag{P}\]

|项|从D/T消元的R|印刷P|结论|
|---|---|---|---|
|参考惯性|(A−I)Ma|(A−I)Ma|相同|
|惯性比例/期望加速度|+AMb（右侧）|+AMb|相同|
|robot-on-object合力|−h（右侧）|−h|相同|
|阻尼|Dv左侧，Du右侧|相同|相同，不能翻相对速度后误判耗散|
|几何弹性|−s在左，或+s在加速度右端|+s在左|符号不同|
|Coriolis/centrifugal|+c右侧|−c|符号不同|
|重力|+g右侧|−g|符号不同|

将P代回原D可得目标左侧与环境力之差为

\[AM(b-a)+D(u-v)+s-f=2(c+g+s).\]

故在一般状态下不是严格代数等价；偶然c+g+s=0不能证明一致。R则使同一残差恒为0（连续式、理想tracking）。

## 4. 能否只靠frame或符号约定解释？

* 同点被动坐标旋转必须同时旋转h/f/g/c/s/M/D和速度，不会选择性翻转三个项。移动参考轴的导数连接项必须两式同步引入；静止状态已排除了该解释。
* 如把he定义改成object-on-robot，式1/2与式3测量的符号也必须变，不能只在22换h。即使整体改h，也不能同时修复s的恢复方向。
* 如改DeltaV=reference−desired，必须同时改式20/23及式11/15的弹性定义；这不是原文同组定义下的等价变化，也违反本轮冻结几何误差要求。
* 如把g当作实际重力作用力而非原式2的左侧g，必须同时改式2。原文g=[−m g0,0]及静止h=g已确定当前约定。
* 若作者软件另有传感器/误差/重力约定，可能实现了某种一致系统；当前PDF没有提供能确认的软件或勘误证据。不能据本恢复断言原作者实验错误。

## 5. 可检验的物理后果及边界

静止悬空，u=v=b=a=0、s=c=0、h=g：R给a=0，P给a=−2[(A−I)M]⁻¹g。对正/负小误差，R的弹性项推动参考向desired；P的同项相反。目标环境阻抗的等效质量AM仍由真实M按比例限定，未加入新任务控制器。

唯一候选命名为**Caccavale 2008 — Equation-Consistent Adapted Baseline / CACCAVALE-DERIVED-EQ22**。不能称原论文未经修改的完全忠实实现，也没有确认作者原软件用了R。是否进入真实候选由下一阶段独立静态、六轴、耗散、动态原式D/T重构及坐标测试决定，不能靠短窗调参改符号。

数值积分继续冻结C6的1ms implicit-D/held-geometry方案。必须分开检验连续ODE(R-a)与有限步数值实现：continuous raw a须满足原D/T；执行的implicit-D a使用v_next=v+dt a进入D项，满足同一离散代数式，其瞬时连续式残差一般不为零。该差异是C6既有离散化，不能把它隐藏为“1ms时也精确实现连续式23”，也不能擅自改积分器消除此差异。
'''
    (OUT/'EQ22_SOURCE_DERIVATION.md').write_text(text)
    write_json(OUT/'PHASE_A_DERIVATION_DECISION.json',dict(completed_at=now(),unique_candidate_under_declared_conventions=True,
        candidate_equation='(A-I) M a + D v - s = -h + c + g + A M b + D u',
        ideal_actual_equals_reference_assumption=True,alpha_strictly_greater_than1=True,
        authors_software_not_confirmed=True,no_candidate_robot_controller_built_yet=True,no_closed_loop_used_to_select_signs=True))
    print('Phase A: independent D/T elimination complete; single conditional candidate',flush=True)


if __name__=='__main__':main()
