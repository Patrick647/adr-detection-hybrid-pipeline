#!/usr/bin/env python3
"""
Expand test dataset from 300 to ~450 messages.
Focus: more Medium/Hard difficulty messages for Q1-grade evaluation.
Adds `source: "simulated"` field to all messages.
"""

import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(SCRIPT_DIR, "test_dataset.json")
OUTPUT_PATH = os.path.join(SCRIPT_DIR, "test_dataset_v2.json")

# ═══════════════════════════════════════════════════════════════
# New Medium Positive messages (P151-P180): brand names, typos,
# abbreviations, multi-drug, colloquial Chinese
# ═══════════════════════════════════════════════════════════════
NEW_MEDIUM_POSITIVE = [
    {"id": "P151", "text": "诺雷得打完后潮热出汗特别厉害 晚上睡不好", "is_adr": True, "drug_name": "戈舍瑞林", "symptoms": "潮热、盗汗、失眠", "patient_id": "", "difficulty": "medium", "category": "商品名+多症状"},
    {"id": "P152", "text": "P2030501用了妈富隆后头痛恶心 乳房也胀", "is_adr": True, "drug_name": "去氧孕烯炔雌醇片", "symptoms": "头痛、恶心、乳房胀痛", "patient_id": "P2030501", "difficulty": "medium", "category": "商品名+多症状"},
    {"id": "P153", "text": "益赛普打了后注射的地方红肿疼", "is_adr": True, "drug_name": "依那西普", "symptoms": "注射部位红肿", "patient_id": "", "difficulty": "medium", "category": "商品名+注射反应"},
    {"id": "P154", "text": "特罗凯吃了半个月开始长皮疹 脸上身上都有", "is_adr": True, "drug_name": "厄洛替尼", "symptoms": "皮疹", "patient_id": "", "difficulty": "medium", "category": "商品名+靶向药"},
    {"id": "P155", "text": "P2030602 打了立其丁后血压低了 头晕站不稳", "is_adr": True, "drug_name": "酚妥拉明", "symptoms": "低血压、头晕", "patient_id": "P2030602", "difficulty": "medium", "category": "商品名+血压"},
    {"id": "P156", "text": "速碧林注射后肚子上一片青紫", "is_adr": True, "drug_name": "那屈肝素钙", "symptoms": "皮下淤青", "patient_id": "", "difficulty": "medium", "category": "商品名+注射反应"},
    {"id": "P157", "text": "赫塞汀输完后心率加快 心脏彩超要复查", "is_adr": True, "drug_name": "曲妥珠单抗", "symptoms": "心率加快", "patient_id": "", "difficulty": "medium", "category": "商品名+靶向药心脏毒性"},
    {"id": "P158", "text": "丽珠得乐吃了后大便发黑 吓坏了", "is_adr": True, "drug_name": "枸橼酸铋钾", "symptoms": "黑便", "patient_id": "", "difficulty": "medium", "category": "商品名+预期反应"},
    {"id": "P159", "text": "力蜚能和保灵孕宝一起吃的 胃不舒服便秘", "is_adr": True, "drug_name": "多糖铁、保灵孕宝", "symptoms": "胃不适、便秘", "patient_id": "", "difficulty": "medium", "category": "多商品名联用"},
    {"id": "P160", "text": "P2030703 昨天滴注万古 今天脖子和前胸发红", "is_adr": True, "drug_name": "万古霉素", "symptoms": "红人综合征", "patient_id": "P2030703", "difficulty": "medium", "category": "缩写+特征性ADR"},
    {"id": "P161", "text": "来适可吃了后肌肉疼 小腿酸痛得厉害", "is_adr": True, "drug_name": "氟伐他汀", "symptoms": "肌肉痛", "patient_id": "", "difficulty": "medium", "category": "商品名+他汀肌毒性"},
    {"id": "P162", "text": "吉西它滨化疗后发热39度 血象低", "is_adr": True, "drug_name": "吉西他滨", "symptoms": "发热、骨髓抑制", "patient_id": "", "difficulty": "medium", "category": "错别字+化疗"},
    {"id": "P163", "text": "利福平吃了之后小便变红了 是正常的吗", "is_adr": True, "drug_name": "利福平", "symptoms": "尿液变色", "patient_id": "", "difficulty": "medium", "category": "药物+预期效应问句"},
    {"id": "P164", "text": "P2030804 5-FU连续泵入第三天 口腔溃疡严重", "is_adr": True, "drug_name": "氟尿嘧啶", "symptoms": "口腔溃疡", "patient_id": "P2030804", "difficulty": "medium", "category": "缩写+化疗"},
    {"id": "P165", "text": "拜阿司匹林吃了之后胃痛 大便隐血阳性", "is_adr": True, "drug_name": "阿司匹林肠溶片", "symptoms": "胃痛、消化道出血", "patient_id": "", "difficulty": "medium", "category": "商品名+消化道"},
    {"id": "P166", "text": "泰索帝化疗后水肿厉害 脚都穿不进鞋了", "is_adr": True, "drug_name": "多西他赛", "symptoms": "水肿", "patient_id": "", "difficulty": "medium", "category": "商品名+化疗"},
    {"id": "P167", "text": "得舒特吃了后口干 视力也有点模糊", "is_adr": True, "drug_name": "匹维溴铵", "symptoms": "口干、视力模糊", "patient_id": "", "difficulty": "medium", "category": "商品名+抗胆碱"},
    {"id": "P168", "text": "美罗华输注时候寒颤发热了 速度调慢了好点", "is_adr": True, "drug_name": "利妥昔单抗", "symptoms": "寒颤、发热", "patient_id": "", "difficulty": "medium", "category": "商品名+输注反应"},
    {"id": "P169", "text": "百令胶囊吃了之后嗓子哑了 声音沙哑", "is_adr": True, "drug_name": "百令胶囊", "symptoms": "声音嘶哑", "patient_id": "", "difficulty": "medium", "category": "中成药+少见ADR"},
    {"id": "P170", "text": "P2030905 LP方案化疗后恶心呕吐骨痛 白细胞2.3", "is_adr": True, "drug_name": "LP方案", "symptoms": "恶心、呕吐、骨痛、白细胞减少", "patient_id": "P2030905", "difficulty": "medium", "category": "方案缩写+多症状"},
    {"id": "P171", "text": "甲硝锉吃了后嘴里金属味 恶心想吐", "is_adr": True, "drug_name": "甲硝唑", "symptoms": "口腔金属味、恶心", "patient_id": "", "difficulty": "medium", "category": "错别字+特征性ADR"},
    {"id": "P172", "text": "泮托拉唑和左氧氟沙星同时输的 都说头晕", "is_adr": True, "drug_name": "泮托拉唑、左氧氟沙星", "symptoms": "头晕", "patient_id": "", "difficulty": "medium", "category": "多药联用+不确定归因"},
    {"id": "P173", "text": "思则凯打了一针后注射处红包硬结", "is_adr": True, "drug_name": "西曲瑞克", "symptoms": "注射部位硬结", "patient_id": "", "difficulty": "medium", "category": "商品名+辅助生殖"},
    {"id": "P174", "text": "P2031006 卡培它滨吃了手脱皮 手掌都红了", "is_adr": True, "drug_name": "卡培他滨", "symptoms": "手足综合征", "patient_id": "P2031006", "difficulty": "medium", "category": "错别字+特征性ADR"},
    {"id": "P175", "text": "阿帕替尼吃了后血压升到160/100 头痛", "is_adr": True, "drug_name": "阿帕替尼", "symptoms": "高血压、头痛", "patient_id": "", "difficulty": "medium", "category": "靶向药+高血压"},
    {"id": "P176", "text": "复方甘草酸苷输了后低钾了 浑身没力气", "is_adr": True, "drug_name": "复方甘草酸苷", "symptoms": "低钾血症、乏力", "patient_id": "", "difficulty": "medium", "category": "药物+电解质紊乱"},
    {"id": "P177", "text": "二甲双胍吃了后拉肚子 一天好几次 受不了", "is_adr": True, "drug_name": "二甲双胍", "symptoms": "腹泻", "patient_id": "", "difficulty": "medium", "category": "口语化+消化道"},
    {"id": "P178", "text": "P2031107 艾素化疗后指甲变黑了 快掉了", "is_adr": True, "drug_name": "多西他赛", "symptoms": "甲变色", "patient_id": "P2031107", "difficulty": "medium", "category": "商品名+化疗皮肤"},
    {"id": "P179", "text": "奥拉帕尼吃了之后恶心特别厉害 贫血也加重了", "is_adr": True, "drug_name": "奥拉帕利", "symptoms": "恶心、贫血", "patient_id": "", "difficulty": "medium", "category": "错别字+靶向药"},
    {"id": "P180", "text": "醋酸甲地孕酮片吃了两周 体重涨了5斤", "is_adr": True, "drug_name": "醋酸甲地孕酮", "symptoms": "体重增加", "patient_id": "", "difficulty": "medium", "category": "内分泌药ADR"},
]

# ═══════════════════════════════════════════════════════════════
# New Hard Positive messages (P181-P215): implicit ADR signals,
# vague descriptions, indirect references, temporal uncertainty
# ═══════════════════════════════════════════════════════════════
NEW_HARD_POSITIVE = [
    {"id": "P181", "text": "P2031208 今天查房发现双下肢明显水肿 跟上周开始吃的那个新药有关吗", "is_adr": True, "drug_name": "", "symptoms": "水肿", "patient_id": "P2031208", "difficulty": "hard", "category": "因果探询+时序线索"},
    {"id": "P182", "text": "22床最近听力好像下降了 最近一周一直在用什么药来着", "is_adr": True, "drug_name": "", "symptoms": "听力下降", "patient_id": "", "difficulty": "hard", "category": "耳毒性暗示+不确定"},
    {"id": "P183", "text": "那个试管婴儿的病人 促排到第8天说肚子胀得不行", "is_adr": True, "drug_name": "", "symptoms": "腹胀", "patient_id": "", "difficulty": "hard", "category": "辅助生殖OHSS暗示"},
    {"id": "P184", "text": "P2031309 查了肌酐升到380了 之前120正常的 要不要停那个药", "is_adr": True, "drug_name": "", "symptoms": "肌酐升高", "patient_id": "P2031309", "difficulty": "hard", "category": "检验恶化+停药建议"},
    {"id": "P185", "text": "小李你看一下 这个病人从开始吃那个靶向药就没好好吃饭", "is_adr": True, "drug_name": "", "symptoms": "食欲减退", "patient_id": "", "difficulty": "hard", "category": "指代不清+消化道"},
    {"id": "P186", "text": "上次出院后她自己加了个什么中药 回来就全身长红疹", "is_adr": True, "drug_name": "", "symptoms": "皮疹", "patient_id": "", "difficulty": "hard", "category": "院外自行加药"},
    {"id": "P187", "text": "你们科有没有遇到过打完生长因子后全身骨头疼的", "is_adr": True, "drug_name": "", "symptoms": "骨痛", "patient_id": "", "difficulty": "hard", "category": "经验咨询—间接ADR"},
    {"id": "P188", "text": "P2031410 第二个周期第5天 谷丙转氨酶飙到450 先停化疗", "is_adr": True, "drug_name": "", "symptoms": "转氨酶升高", "patient_id": "P2031410", "difficulty": "hard", "category": "检验异常+化疗停药"},
    {"id": "P189", "text": "早上护士说5床晚上又吐了 应该跟昨天的药有关", "is_adr": True, "drug_name": "", "symptoms": "呕吐", "patient_id": "", "difficulty": "hard", "category": "护士转述+时间推断"},
    {"id": "P190", "text": "这个方案对肾脏影响太大了 尿量明显少了", "is_adr": True, "drug_name": "", "symptoms": "少尿", "patient_id": "", "difficulty": "hard", "category": "器官毒性评价"},
    {"id": "P191", "text": "P2031511 开始免疫治疗后甲功出问题了 TSH飙高", "is_adr": True, "drug_name": "", "symptoms": "甲状腺功能异常", "patient_id": "P2031511", "difficulty": "hard", "category": "免疫治疗+内分泌毒性"},
    {"id": "P192", "text": "那个吃中药调理的孕妇 今天来说牙龈出血鼻子也出血", "is_adr": True, "drug_name": "", "symptoms": "牙龈出血、鼻出血", "patient_id": "", "difficulty": "hard", "category": "中药ADR+出血"},
    {"id": "P193", "text": "我记得上次讨论过 有个病人用了什么药后出现间质性肺炎的", "is_adr": True, "drug_name": "", "symptoms": "间质性肺炎", "patient_id": "", "difficulty": "hard", "category": "回忆性描述"},
    {"id": "P194", "text": "住院都半个月了 每天吃那么多药 现在满嘴溃疡", "is_adr": True, "drug_name": "", "symptoms": "口腔溃疡", "patient_id": "", "difficulty": "hard", "category": "多药+时间累积"},
    {"id": "P195", "text": "P2031612 不知道怎么回事 用完那组液体后突然说看东西重影", "is_adr": True, "drug_name": "", "symptoms": "复视", "patient_id": "P2031612", "difficulty": "hard", "category": "罕见神经ADR"},
    {"id": "P196", "text": "今天皮肤科会诊了 说那个药疹的可能性大 建议停药", "is_adr": True, "drug_name": "", "symptoms": "药疹", "patient_id": "", "difficulty": "hard", "category": "会诊结论+间接"},
    {"id": "P197", "text": "@药师 有个病人抱怨用完药后耳朵嗡嗡响 要不要报", "is_adr": True, "drug_name": "", "symptoms": "耳鸣", "patient_id": "", "difficulty": "hard", "category": "@提及+是否上报"},
    {"id": "P198", "text": "化疗那组病人 有两个出现了不同程度的周围神经病变", "is_adr": True, "drug_name": "", "symptoms": "周围神经病变", "patient_id": "", "difficulty": "hard", "category": "群体性+专业术语"},
    {"id": "P199", "text": "P2031713 她老公说 吃了你们开的药后人变傻了 反应特别慢", "is_adr": True, "drug_name": "", "symptoms": "认知障碍", "patient_id": "P2031713", "difficulty": "hard", "category": "家属主诉+口语化"},
    {"id": "P200", "text": "用完那个生物制剂后关节肿了 跟治之前的病反而加重了", "is_adr": True, "drug_name": "", "symptoms": "关节肿痛", "patient_id": "", "difficulty": "hard", "category": "治疗矛盾+加重"},
    {"id": "P201", "text": "她月经已经三个月没来了 是不是跟长期吃的那个药有关", "is_adr": True, "drug_name": "", "symptoms": "闭经", "patient_id": "", "difficulty": "hard", "category": "长期用药+内分泌"},
    {"id": "P202", "text": "P2031814 第三次化疗后出了带状疱疹", "is_adr": True, "drug_name": "", "symptoms": "带状疱疹", "patient_id": "P2031814", "difficulty": "hard", "category": "免疫抑制+感染"},
    {"id": "P203", "text": "输液的时候护士发现手背血管那块皮肤都黑了", "is_adr": True, "drug_name": "", "symptoms": "静脉炎", "patient_id": "", "difficulty": "hard", "category": "给药途径相关"},
    {"id": "P204", "text": "这个病人说自从开始治疗后做噩梦 睡觉很不踏实", "is_adr": True, "drug_name": "", "symptoms": "噩梦、睡眠障碍", "patient_id": "", "difficulty": "hard", "category": "精神神经ADR"},
    {"id": "P205", "text": "P2031915 她到底为什么突然血糖升到15了 之前一直正常的", "is_adr": True, "drug_name": "", "symptoms": "血糖升高", "patient_id": "P2031915", "difficulty": "hard", "category": "检验异常+因果疑问"},
    {"id": "P206", "text": "那个孕妇说闻到食物味道就恶心 但她已经过了孕早期了 会不会是药的原因", "is_adr": True, "drug_name": "", "symptoms": "恶心", "patient_id": "", "difficulty": "hard", "category": "鉴别诊断型"},
    {"id": "P207", "text": "三楼有个术后用了镇痛泵的 一直在抓身上 浑身痒", "is_adr": True, "drug_name": "", "symptoms": "瘙痒", "patient_id": "", "difficulty": "hard", "category": "剂型指代+皮肤"},
    {"id": "P208", "text": "家属投诉说 孩子用了药后一直嗜睡 叫都叫不醒", "is_adr": True, "drug_name": "", "symptoms": "嗜睡", "patient_id": "", "difficulty": "hard", "category": "家属投诉+儿童"},
    {"id": "P209", "text": "P2032016 我觉得那个尿蛋白3+不正常 查查是不是肾毒性", "is_adr": True, "drug_name": "", "symptoms": "蛋白尿", "patient_id": "P2032016", "difficulty": "hard", "category": "检验+肾毒性怀疑"},
    {"id": "P210", "text": "谁帮我查一下 8床从什么时候开始血小板下降的 跟用药时间对得上不", "is_adr": True, "drug_name": "", "symptoms": "血小板减少", "patient_id": "", "difficulty": "hard", "category": "时序分析请求"},
    {"id": "P211", "text": "出院后在家自己贴的膏药 贴的地方全起泡了", "is_adr": True, "drug_name": "", "symptoms": "皮肤水泡", "patient_id": "", "difficulty": "hard", "category": "院外外用药"},
    {"id": "P212", "text": "P2032117 每次输完那个药当晚就发烧 输了三次都这样", "is_adr": True, "drug_name": "", "symptoms": "发热", "patient_id": "P2032117", "difficulty": "hard", "category": "反复激发阳性"},
    {"id": "P213", "text": "吃了保健品后觉得心跳快 问我要不要去急诊", "is_adr": True, "drug_name": "", "symptoms": "心悸", "patient_id": "", "difficulty": "hard", "category": "保健品+心脏"},
    {"id": "P214", "text": "隔壁科转过来的 说用了什么药后皮肤变黄 眼睛也黄", "is_adr": True, "drug_name": "", "symptoms": "黄疸", "patient_id": "", "difficulty": "hard", "category": "转科信息+肝损"},
    {"id": "P215", "text": "老太太说吃了那个安眠药后白天迷迷糊糊的 差点摔了", "is_adr": True, "drug_name": "", "symptoms": "嗜睡", "patient_id": "", "difficulty": "hard", "category": "跌倒风险+口语"},
]

# ═══════════════════════════════════════════════════════════════
# New Medium Negative messages (N151-N175): drug names + medical
# terms but NOT ADR events
# ═══════════════════════════════════════════════════════════════
NEW_MEDIUM_NEGATIVE = [
    {"id": "N151", "text": "卡培他滨用法是餐后30分钟 连吃14天休7天", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "用法说明—含药名非ADR"},
    {"id": "N152", "text": "P2032218 顺铂水化方案开好了 注意24小时尿量", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2032218", "difficulty": "medium", "category": "水化方案—含药名非ADR"},
    {"id": "N153", "text": "厄洛替尼的药准备好了吗 下午要发给5床", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "发药提醒—含药名非ADR"},
    {"id": "N154", "text": "曲妥珠单抗需要做心脏评估才能用 心超约了吗", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "用药前评估—含药名"},
    {"id": "N155", "text": "P2032319 贝伐珠单抗今天第四周期 剂量按体重算", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2032319", "difficulty": "medium", "category": "治疗进度—含药名非ADR"},
    {"id": "N156", "text": "替加氟和卡培他滨不能一起用 有配伍禁忌", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "配伍禁忌—含多药名"},
    {"id": "N157", "text": "奥沙利铂需要避光 护士注意一下输液管", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "注意事项—含药名非ADR"},
    {"id": "N158", "text": "P2032420 多西他赛预处理地塞米松已经口服了", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2032420", "difficulty": "medium", "category": "预处理—含药名非ADR"},
    {"id": "N159", "text": "丙泊酚过敏史的病人麻醉方案要换 通知麻醉科", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "过敏史应对—非当次ADR"},
    {"id": "N160", "text": "万古霉素谷浓度什么时候抽 输完后多久", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "药物监测—含药名非ADR"},
    {"id": "N161", "text": "利妥昔单抗第一次输注速度要慢 50mg/h开始", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "输注速度—含药名非ADR"},
    {"id": "N162", "text": "P2032521 免疫治疗前要查PD-L1表达 结果还没出", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2032521", "difficulty": "medium", "category": "治疗前检查—非ADR"},
    {"id": "N163", "text": "吉西他滨和顺铂是GP方案 这个科室常用", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "方案讨论—含药名非ADR"},
    {"id": "N164", "text": "环磷酰胺价格调整了 药房那边有通知", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "药价信息—含药名非ADR"},
    {"id": "N165", "text": "奥美拉唑和氯吡格雷能一起用吗 消化科会诊说什么", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "药物相互作用咨询"},
    {"id": "N166", "text": "P2032622 化疗结束 嘱咐回家多喝水 下次化疗预约好了", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2032622", "difficulty": "medium", "category": "出院宣教—非ADR"},
    {"id": "N167", "text": "甲氨蝶呤和来氟米特不要联合使用 肝毒性叠加", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "联合用药禁忌—理论"},
    {"id": "N168", "text": "阿帕替尼需要空腹吃还是饭后吃 说明书怎么写的", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "用法咨询—含药名非ADR"},
    {"id": "N169", "text": "P2032723的他莫昔芬还要继续吃 五年方案", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2032723", "difficulty": "medium", "category": "长期用药计划—非ADR"},
    {"id": "N170", "text": "注射用伏立康唑配液用生理盐水 不要用葡萄糖", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "配液要求—含药名非ADR"},
    {"id": "N171", "text": "贝伐珠单抗的适应症是什么 这个妇科能用吗", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "适应症咨询—含药名"},
    {"id": "N172", "text": "铂类药物都有肾毒性风险 用药期间要监测肾功能", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "用药注意—理论非ADR"},
    {"id": "N173", "text": "P2032824 今天开始TC方案 紫杉醇+卡铂 已签知情同意", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2032824", "difficulty": "medium", "category": "化疗启动—含药名非ADR"},
    {"id": "N174", "text": "多西他赛的生物等效性研究出来了吗 国产和进口差异大吗", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "学术讨论—含药名非ADR"},
    {"id": "N175", "text": "奥拉帕利纳入了国谈品种 价格降了不少 可以开了", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "medium", "category": "医保信息—含药名非ADR"},
]

# ═══════════════════════════════════════════════════════════════
# New Hard Negative messages (N176-N215): symptom-containing
# messages that are NOT ADR (disease, procedures, etc.)
# ═══════════════════════════════════════════════════════════════
NEW_HARD_NEGATIVE = [
    {"id": "N176", "text": "P2032925 腹水增多了 但这是卵巢癌进展的表现 不是药的问题", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2032925", "difficulty": "hard", "category": "疾病进展—含症状非ADR"},
    {"id": "N177", "text": "她的肝功异常是乙肝活动期引起的 跟化疗药没关系", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "合并症—含检验非ADR"},
    {"id": "N178", "text": "出血是子宫肌瘤导致的 手术指征已经够了", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "疾病症状—含出血非ADR"},
    {"id": "N179", "text": "P2033026 腹痛加重 影像提示肠梗阻 跟化疗无关 外科会诊", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2033026", "difficulty": "hard", "category": "并发症—含症状非ADR"},
    {"id": "N180", "text": "呕吐三天了 但她怀孕8周 就是早孕反应", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "妊娠反应—含严重症状"},
    {"id": "N181", "text": "血小板4万 但是这个病人本来就是ITP 免疫性血小板减少", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "原发血液病—含检验"},
    {"id": "N182", "text": "P2033127 QT间期延长 但入院前的心电图就这样 不是新出现的", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2033127", "difficulty": "hard", "category": "基线异常—含心电图"},
    {"id": "N183", "text": "皮疹是带状疱疹 不是药物过敏 水泡沿神经分布的", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "感染性皮疹—含症状"},
    {"id": "N184", "text": "白蛋白低是肿瘤消耗的表现 营养跟不上 不是药损", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "肿瘤消耗—含检验"},
    {"id": "N185", "text": "P2033228 肾功能恶化了 但超声提示是肾后性梗阻 输尿管结石", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2033228", "difficulty": "hard", "category": "机械性梗阻—含检验"},
    {"id": "N186", "text": "双侧乳房胀痛 但她正好是月经前期 每个月都这样", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "经前期综合征—含症状"},
    {"id": "N187", "text": "夜间盗汗 但她有结核病史 要排除结核复发", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "感染鉴别—含症状"},
    {"id": "N188", "text": "P2033329 咳嗽痰多 但胸部CT是肺炎 抗感染治疗", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2033329", "difficulty": "hard", "category": "肺部感染—含症状"},
    {"id": "N189", "text": "抽搐了一次 但她有癫痫病史 脑电图也异常 不是药物诱发", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "既往癫痫—含严重症状"},
    {"id": "N190", "text": "腹泻严重 但大便培养出了沙门菌 食物中毒", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "感染性腹泻—含症状"},
    {"id": "N191", "text": "P2033430 血糖高到22了 但她本身就是糖尿病 今天没打胰岛素", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2033430", "difficulty": "hard", "category": "原发病控制不佳—含检验"},
    {"id": "N192", "text": "关节红肿热痛 痛风发作了 尿酸850 不是药的问题", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "痛风发作—含症状"},
    {"id": "N193", "text": "她突然意识不清了 血糖测了才2.1 低血糖 赶紧推糖", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "低血糖急症—含严重症状"},
    {"id": "N194", "text": "P2033531 血压升到190/110 但她自己降压药三天没吃了", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2033531", "difficulty": "hard", "category": "停药反跳—含严重症状"},
    {"id": "N195", "text": "手术切口裂开了 感染了 需要再次清创缝合", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "手术并发症—含症状"},
    {"id": "N196", "text": "产后大出血2000ml 但这是胎盘残留导致的 跟用药无关", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "产科并发症—含严重症状"},
    {"id": "N197", "text": "P2033632 心率快到130 但她是甲亢 T3T4都高", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2033632", "difficulty": "hard", "category": "内分泌疾病—含症状"},
    {"id": "N198", "text": "她说胸痛 但心电图和心肌酶都正常 考虑肋间神经痛", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "非心源性胸痛—含症状"},
    {"id": "N199", "text": "黄疸越来越重 但影像提示胆道梗阻 可能需要ERCP", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "梗阻性黄疸—含症状"},
    {"id": "N200", "text": "P2033733 凝血功能异常 但她是肝硬化晚期 凝血因子合成不足", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2033733", "difficulty": "hard", "category": "肝功能衰竭—含检验"},
    {"id": "N201", "text": "全身水肿 但心超提示心衰 NT-proBNP 8000多 不是药物反应", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "心衰—含严重症状"},
    {"id": "N202", "text": "视力下降厉害 但眼底检查是糖网病变 III期了", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "糖尿病并发症—含症状"},
    {"id": "N203", "text": "P2033834 双下肢无力 核磁提示脊髓压迫 肿瘤转移", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2033834", "difficulty": "hard", "category": "肿瘤转移—含神经症状"},
    {"id": "N204", "text": "肚子痛 但是阑尾炎 CT看到了 今天要急诊手术", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "急腹症—含症状非ADR"},
    {"id": "N205", "text": "她反复说口渴多尿 但血糖20多 就是糖尿病的三多一少", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "糖尿病典型症状—非ADR"},
    {"id": "N206", "text": "P2033935 咯血了 但她本身是支气管扩张 不是药物导致的", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2033935", "difficulty": "hard", "category": "原发呼吸病—含严重症状"},
    {"id": "N207", "text": "孩子发烧 40度 但流感检测阳性 不是用药后的反应", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "感染性发热—含儿童"},
    {"id": "N208", "text": "麻醉恢复期躁动 是全麻苏醒期的正常表现 会自行好转", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "麻醉恢复—含症状"},
    {"id": "N209", "text": "P2034036 癌痛评分8分 需要调整镇痛方案 不是新的不良反应", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2034036", "difficulty": "hard", "category": "疼痛管理—含症状非ADR"},
    {"id": "N210", "text": "她情绪低落不想说话 但她最近确诊恶性肿瘤 心理问题", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "心理反应—含症状非ADR"},
    {"id": "N211", "text": "P2034137 深静脉血栓 但她卧床两周了 是制动导致的 不是药", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2034137", "difficulty": "hard", "category": "制动并发症—含症状"},
    {"id": "N212", "text": "膝关节积液 但关节穿刺液是炎性的 滑膜炎 不是药物反应", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "关节炎—含症状非ADR"},
    {"id": "N213", "text": "尿血了 但是导尿管摩擦导致的 护士操作时弄的", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "操作损伤—含症状"},
    {"id": "N214", "text": "P2034238 突然气喘呼吸困难 但她哮喘发作了 用了沙丁胺醇后好了", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "P2034238", "difficulty": "hard", "category": "哮喘发作—含药名+症状"},
    {"id": "N215", "text": "腹胀排气排便停止 考虑术后粘连性肠梗阻 不是药的副作用", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "hard", "category": "术后并发症—含症状"},
]

# ═══════════════════════════════════════════════════════════════
# New Easy Positive messages (P216-P225): broader drug coverage
# ═══════════════════════════════════════════════════════════════
NEW_EASY_POSITIVE = [
    {"id": "P216", "text": "P2034301 阿莫西林克拉维酸钾后腹泻恶心", "is_adr": True, "drug_name": "阿莫西林克拉维酸钾", "symptoms": "腹泻、恶心", "patient_id": "P2034301", "difficulty": "easy", "category": "抗感染ADR"},
    {"id": "P217", "text": "P2034402 环磷酰胺化疗后脱发严重白细胞减少", "is_adr": True, "drug_name": "环磷酰胺", "symptoms": "脱发、白细胞减少", "patient_id": "P2034402", "difficulty": "easy", "category": "化疗ADR"},
    {"id": "P218", "text": "P2034503 布洛芬后胃痛消化道出血", "is_adr": True, "drug_name": "布洛芬", "symptoms": "胃痛、消化道出血", "patient_id": "P2034503", "difficulty": "easy", "category": "NSAIDs ADR"},
    {"id": "P219", "text": "P2034604 奥沙利铂化疗后手脚麻木冷刺激加重", "is_adr": True, "drug_name": "奥沙利铂", "symptoms": "手脚麻木", "patient_id": "P2034604", "difficulty": "easy", "category": "化疗神经毒性"},
    {"id": "P220", "text": "P2034705 他莫昔芬后子宫内膜增厚潮热", "is_adr": True, "drug_name": "他莫昔芬", "symptoms": "子宫内膜增厚、潮热", "patient_id": "P2034705", "difficulty": "easy", "category": "内分泌药ADR"},
    {"id": "P221", "text": "P2034806 伏立康唑后视觉异常看东西发亮", "is_adr": True, "drug_name": "伏立康唑", "symptoms": "视觉异常", "patient_id": "P2034806", "difficulty": "easy", "category": "抗真菌药ADR"},
    {"id": "P222", "text": "P2034907 左氧氟沙星后跟腱痛头晕", "is_adr": True, "drug_name": "左氧氟沙星", "symptoms": "跟腱痛、头晕", "patient_id": "P2034907", "difficulty": "easy", "category": "喹诺酮ADR"},
    {"id": "P223", "text": "P2035008 丙戊酸钠后嗜睡体重增加", "is_adr": True, "drug_name": "丙戊酸钠", "symptoms": "嗜睡、体重增加", "patient_id": "P2035008", "difficulty": "easy", "category": "抗癫痫药ADR"},
    {"id": "P224", "text": "P2035109 利奈唑胺后血小板减少", "is_adr": True, "drug_name": "利奈唑胺", "symptoms": "血小板减少", "patient_id": "P2035109", "difficulty": "easy", "category": "抗菌药ADR"},
    {"id": "P225", "text": "P2035210 替吉奥化疗后口腔溃疡色素沉着", "is_adr": True, "drug_name": "替吉奥", "symptoms": "口腔溃疡、色素沉着", "patient_id": "P2035210", "difficulty": "easy", "category": "化疗ADR"},
]

# ═══════════════════════════════════════════════════════════════
# New Easy Negative messages (N216-N225): simple daily chat
# ═══════════════════════════════════════════════════════════════
NEW_EASY_NEGATIVE = [
    {"id": "N216", "text": "明天早会谁做PPT汇报", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "easy", "category": "工作安排"},
    {"id": "N217", "text": "打印机没纸了 谁帮忙加一下", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "easy", "category": "后勤"},
    {"id": "N218", "text": "下午有个会诊 消化内科的", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "easy", "category": "工作安排"},
    {"id": "N219", "text": "微信群里的通知大家都看了吗", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "easy", "category": "日常沟通"},
    {"id": "N220", "text": "年终考核材料交了没有 催好几遍了", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "easy", "category": "行政"},
    {"id": "N221", "text": "护工阿姨今天请假了 谁帮忙看一下", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "easy", "category": "人事"},
    {"id": "N222", "text": "科研课题申报截止下周五 别忘了", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "easy", "category": "学术"},
    {"id": "N223", "text": "上午手术顺利 病人送回病房了", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "easy", "category": "手术通知"},
    {"id": "N224", "text": "实习生带教安排出来了 分三个组", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "easy", "category": "教学"},
    {"id": "N225", "text": "病区卫生检查合格了 辛苦大家", "is_adr": False, "drug_name": "", "symptoms": "", "patient_id": "", "difficulty": "easy", "category": "后勤"},
]


def main():
    # Load existing dataset
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    existing = data["messages"]
    print(f"Existing: {len(existing)} messages")

    # Add source field to existing messages
    for msg in existing:
        msg["source"] = "simulated"

    # Collect all new messages
    new_messages = (
        NEW_MEDIUM_POSITIVE
        + NEW_HARD_POSITIVE
        + NEW_MEDIUM_NEGATIVE
        + NEW_HARD_NEGATIVE
        + NEW_EASY_POSITIVE
        + NEW_EASY_NEGATIVE
    )

    # Add source field to new messages
    for msg in new_messages:
        msg["source"] = "simulated"

    print(f"New: {len(new_messages)} messages")
    print(f"  Medium Positive: {len(NEW_MEDIUM_POSITIVE)}")
    print(f"  Hard Positive: {len(NEW_HARD_POSITIVE)}")
    print(f"  Medium Negative: {len(NEW_MEDIUM_NEGATIVE)}")
    print(f"  Hard Negative: {len(NEW_HARD_NEGATIVE)}")
    print(f"  Easy Positive: {len(NEW_EASY_POSITIVE)}")
    print(f"  Easy Negative: {len(NEW_EASY_NEGATIVE)}")

    # Merge
    all_messages = existing + new_messages
    total = len(all_messages)
    n_pos = sum(1 for m in all_messages if m["is_adr"])
    n_neg = total - n_pos

    # Count by difficulty
    from collections import Counter
    diff_pos = Counter()
    diff_neg = Counter()
    for m in all_messages:
        d = m["difficulty"]
        if m["is_adr"]:
            diff_pos[d] += 1
        else:
            diff_neg[d] += 1

    print(f"\nTotal: {total} messages ({n_pos} positive, {n_neg} negative)")
    print("\nDistribution:")
    for d in ["easy", "medium", "hard"]:
        print(f"  {d}: {diff_pos[d]} pos + {diff_neg[d]} neg = {diff_pos[d] + diff_neg[d]}")

    # Build output
    output = {
        "metadata": {
            "version": "2.0",
            "created": "2026-02-11",
            "description": "ADR检测与信息抽取标注测试集（扩充版）",
            "total": total,
            "positive": n_pos,
            "negative": n_neg,
            "annotation_guideline": "模拟临床IM消息，覆盖妇产科/药学/肿瘤科常见场景",
            "difficulty_distribution": {
                d: {"positive": diff_pos[d], "negative": diff_neg[d], "total": diff_pos[d] + diff_neg[d]}
                for d in ["easy", "medium", "hard"]
            },
            "expansion_notes": "v2.0: 从300条扩充至450条，重点增加Medium/Hard难度消息",
        },
        "messages": all_messages,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nSaved → {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
