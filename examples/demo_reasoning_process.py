#!/usr/bin/env python
"""推理过程透明化演示

展示 CausalModel 的干预推理和反事实推理过程，让用户看到每一步的因果链条。
"""

from pycie import (
    CausalModel, CausalRelation, CausalRelationType,
    Intervention, Counterfactual, get_causal_reasoner
)


class TransparentReasoner:
    """透明推理器 - 可视化推理过程"""

    def __init__(self, model: CausalModel):
        self.model = model

    def show_intervention(self, variable: str, value):
        """展示干预推理过程"""
        print(f"\n{'='*60}")
        print(f"干预: do({variable} = {value})")
        print(f"{'='*60}")

        # 显示因果图
        print(f"\n因果图结构:")
        for (cause, effect), relation in self.model.relations.items():
            print(f"  {cause} --[{relation.strength:.2f}]--> {effect}")

        # 显示被干预变量的直接原因
        causes = self.model.get_direct_causes(variable)
        print(f"\n{variable} 的直接原因: {causes}")
        print(f"干预后，指向 {variable} 的因果边被切断")

        # 执行干预
        intervention = Intervention(variable, value)
        result = self.model.intervene(intervention)

        print(f"\n干预结果:")
        for var, val in sorted(result.items()):
            if isinstance(val, float):
                print(f"  {var} = {val:.4f}")
            else:
                print(f"  {var} = {val}")

        return result

    def show_counterfactual(self, factual: dict, intervention_var: str, intervention_val):
        """展示反事实推理过程"""
        print(f"\n{'='*60}")
        print(f"反事实: 如果 {intervention_var} 当时 = {intervention_val}，会怎样？")
        print(f"{'='*60}")

        print(f"\n事实世界: {factual}")

        # Step 1: Abduction
        exogenous = self.model._abduce(factual)
        print(f"\nStep 1 - Abduction（推断外生变量/噪声）:")
        for v, val in exogenous.items():
            print(f"  U_{v} = {val:.4f}")

        # Step 2: Action
        modified = factual.copy()
        modified[intervention_var] = intervention_val
        print(f"\nStep 2 - Action（应用干预）:")
        print(f"  修改后世界: {modified}")

        # Step 3: Prediction
        cf = Counterfactual(
            factual_world=factual,
            intervention=Intervention(intervention_var, intervention_val)
        )
        result = self.model.counterfactual(cf)

        print(f"\nStep 3 - Prediction（使用相同噪声预测）:")
        for var, val in sorted(result.items()):
            if isinstance(val, float):
                print(f"  {var} = {val:.4f}")
            else:
                print(f"  {var} = {val}")

        print(f"\n反事实结论:")
        for var in factual:
            if var != intervention_var and var in result:
                diff = result[var] - factual[var]
                if isinstance(diff, float) and abs(diff) > 0.001:
                    print(f"  {var}: {factual[var]:.4f} -> {result[var]:.4f} (变化: {diff:+.4f})")

        return result


def main():
    """运行演示"""
    print("因果推理引擎 - 透明推理演示")
    print("=" * 60)

    # 构建教育因果模型
    model = CausalModel("education_outcome")

    # 结构方程
    model.add_causal_relation(CausalRelation(
        cause="study_time", effect="knowledge",
        relation_type=CausalRelationType.DIRECT,
        strength=0.7,
        mechanism=lambda c: 0.7 * c.get("study_time", 0)
    ))
    model.add_causal_relation(CausalRelation(
        cause="knowledge", effect="exam_score",
        relation_type=CausalRelationType.DIRECT,
        strength=0.6,
        mechanism=lambda c: 0.6 * c.get("knowledge", 0) + 0.2 * c.get("sleep_quality", 0)
    ))
    model.add_causal_relation(CausalRelation(
        cause="sleep_quality", effect="knowledge",
        relation_type=CausalRelationType.DIRECT,
        strength=0.3,
        mechanism=None  # Will be computed via intervention
    ))

    # Use a simplified model for demo (without sleep_quality -> knowledge mechanism conflict)
    model2 = CausalModel("education_simple")
    model2.add_causal_relation(CausalRelation(
        cause="study_time", effect="knowledge",
        relation_type=CausalRelationType.DIRECT,
        strength=0.7,
        mechanism=lambda c: 0.7 * c.get("study_time", 0)
    ))
    model2.add_causal_relation(CausalRelation(
        cause="knowledge", effect="exam_score",
        relation_type=CausalRelationType.DIRECT,
        strength=0.6,
        mechanism=lambda c: 0.6 * c.get("knowledge", 0)
    ))

    reasoner = TransparentReasoner(model2)

    # 演示 1: 干预
    reasoner.show_intervention("study_time", 10)

    # 演示 2: 反事实
    print(f"\n{'='*60}")
    print("反事实推理演示")
    print(f"{'='*60}")

    factual = {"study_time": 5, "knowledge": 3.5, "exam_score": 2.1}
    print(f"\n事实: 学习5小时，知识=3.5，考试=2.1")
    print(f"问题: 如果学习10小时，考试会怎样？")

    # Build model for counterfactual
    cf_model = CausalModel("cf_demo")
    cf_model.add_causal_relation(CausalRelation(
        cause="study_time", effect="knowledge",
        relation_type=CausalRelationType.DIRECT,
        strength=0.7,
        mechanism=lambda c: 0.7 * c.get("study_time", 0)
    ))
    cf_model.add_causal_relation(CausalRelation(
        cause="knowledge", effect="exam_score",
        relation_type=CausalRelationType.DIRECT,
        strength=0.6,
        mechanism=lambda c: 0.6 * c.get("knowledge", 0)
    ))
    cf_model.add_variable("study_time", is_exogenous=True)

    cf_reasoner = TransparentReasoner(cf_model)
    cf_reasoner.show_counterfactual(factual, "study_time", 10)

    print(f"\n{'='*60}")
    print("演示完成")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
