"""Structural families for five sections of the Math2Tex corpus."""

from dataclasses import dataclass
from functools import partial
from random import Random
from string import Template
from typing import Callable

from .schema import Difficulty, Example, Family, Status


@dataclass(frozen=True)
class Notation:
    text: str
    latex: str


Slot = Callable[[Random], Notation]


def symbol(letter: str) -> Slot:
    def sample(rng: Random) -> Notation:
        if rng.random() < 0.18:
            return Notation(letter, letter)
        index = rng.randint(1, 64)
        text = rng.choice((f"{letter}_{index}", f"{letter} с индексом {index}"))
        return Notation(text, f"{letter}_{{{index}}}")

    return sample


def integer(low: int, high: int) -> Slot:
    def sample(rng: Random) -> Notation:
        value = str(rng.randint(low, high))
        return Notation(value, value)

    return sample


def family(
    topic: str,
    difficulty: Difficulty,
    name: str,
    slots: dict[str, Slot],
    prompts: tuple[str, ...],
    latex: str | None = None,
    alternatives: tuple[str, ...] = (),
) -> Family:
    prompt_templates = tuple(Template(prompt) for prompt in prompts)
    formula = Template(latex) if latex is not None else None
    alternative_templates = tuple(Template(item) for item in alternatives)
    status: Status = "ok" if formula else "ambiguous" if alternatives else "insufficient"

    def build(rng: Random) -> Example:
        notation = {name: sampler(rng) for name, sampler in slots.items()}
        prompt = rng.choice(prompt_templates).substitute(
            {name: value.text for name, value in notation.items()}
        )
        values = {name: value.latex for name, value in notation.items()}
        return Example(
            text=prompt,
            latex=formula.substitute(values) if formula else None,
            status=status,
            alternatives=tuple(item.substitute(values) for item in alternative_templates),
        )

    return Family(f"{topic}.{name}", topic, difficulty, build)


topology = partial(family, "topology")
TOPOLOGY_FAMILIES = (
    topology("easy", "closure", {"space": symbol("X"), "subset": symbol("A")}, (
        "Обозначь замыкание множества $subset в пространстве $space через оператор cl с указанием пространства.",
        "В пространстве $space выбрано подмножество $subset. Запиши его замыкание с индексом пространства при cl.",
        "Нужен символ для замыкания подмножества $subset относительно $space. Используй cl с нижним индексом.",
    ), r"\operatorname{cl}_{$space}($subset)"),
    topology("easy", "interior", {"space": symbol("Y"), "subset": symbol("U")}, (
        "Запиши внутренность множества $subset в пространстве $space через оператор int с индексом пространства.",
        "Для подмножества $subset пространства $space обозначь множество его внутренних точек с помощью int.",
        "Нужна относительная внутренность $subset. Укажи пространство $space нижним индексом при int.",
    ), r"\operatorname{int}_{$space}($subset)"),
    topology("easy", "boundary", {"space": symbol("X"), "subset": symbol("B")}, (
        "Обозначь границу $subset в пространстве $space с индексом пространства у символа границы.",
        "Нужно записать топологическую границу множества $subset относительно $space.",
        "Множество $subset лежит в $space. Запиши его границу и укажи объемлющее пространство нижним индексом.",
    ), r"\partial_{$space} $subset"),
    topology("easy", "open_metric_ball", {"metric": symbol("d"), "point": symbol("x"), "radius": integer(1, 30)}, (
        "Запиши открытый метрический шар с центром $point и радиусом $radius. Укажи метрику $metric индексом при B.",
        "Используя обозначение B с индексом метрики $metric, задай открытый шар радиуса $radius вокруг точки $point.",
    ), r"B_{$metric}($point,$radius)"),
    topology("medium", "fundamental_group", {"space": symbol("X"), "point": symbol("x")}, (
        "Запиши обозначение фундаментальной группы пространства $space с базовой точкой $point.",
        "В пространстве $space за базовую точку взята $point. Нужен символ для фундаментальной группы этой пары.",
        "Укажи фундаментальную группу, соответствующую точке $point пространства $space.",
    ), r"\pi_1($space,$point)"),
    topology("medium", "relative_homology", {
        "space": symbol("X"), "subset": symbol("A"), "degree": integer(0, 20),
    }, (
        "Обозначь сингулярную группу относительных гомологий пары ($space, $subset) степени $degree с целыми коэффициентами.",
        "Для подпространства $subset в $space запиши гомологии пары в размерности $degree над целыми числами.",
    ), r"H_{$degree}($space,$subset;\mathbb{Z})"),
    topology("medium", "quotient_open_set", {
        "projection": symbol("q"), "domain": symbol("X"), "codomain": symbol("Y"), "subset": symbol("U"),
    }, (
        "На $codomain задана фактортопология по сюръекции $projection из $domain. Запиши критерий открытости $subset в терминах прообраза и множеств открытых множеств, обозначенных через тау.",
        "Дано факторотображение $projection из $domain в $codomain. Вырази открытость подмножества $subset в $codomain через открытость его полного прообраза, используя обозначения топологий через тау.",
    ), r"$subset\in\tau_{$codomain}\iff $projection^{-1}($subset)\in\tau_{$domain}"),
    topology("medium", "product_basis", {
        "first": symbol("X"), "second": symbol("Y"), "open_first": symbol("U"), "open_second": symbol("V"),
    }, (
        "Базы топологий пространств $first и $second обозначены каллиграфической B с соответствующими индексами. Запиши стандартную базу топологии произведения через прямоугольники $open_first на $open_second.",
        "Запиши базу топологии произведения пространств $first и $second. Возьми декартовы произведения $open_first и $open_second, где множители взяты из баз B с индексами соответствующих пространств.",
    ), r"\{$open_first\times $open_second\mid $open_first\in\mathcal{B}_{$first},\ $open_second\in\mathcal{B}_{$second}\}"),
    topology("hard", "induced_fundamental_group_map", {
        "map": symbol("f"), "domain": symbol("X"), "codomain": symbol("Y"),
        "source_point": symbol("x"), "target_point": symbol("y"),
    }, (
        "Непрерывное отображение $map из $domain в $codomain переводит базовую точку $source_point в базовую точку $target_point. Запиши тип индуцированного гомоморфизма фундаментальных групп, поставив звёздочку снизу.",
        "Дано отмеченное отображение $map из пары ($domain, $source_point) в пару ($codomain, $target_point). Укажи индуцированный гомоморфизм фундаментальных групп вместе с его областью определения и областью значений.",
    ), r"{$map}_{*}:\pi_1($domain,$source_point)\to\pi_1($codomain,$target_point)"),
    topology("hard", "relative_long_exact_sequence", {
        "space": symbol("X"), "subspace": symbol("A"), "degree": integer(2, 25), "coefficients": symbol("G"),
    }, (
        "Запиши четыре члена длинной точной последовательности гомологий пары ($space, $subspace), от гомологии подпространства степени $degree до следующей гомологии подпространства. Коэффициенты в абелевой группе $coefficients, первую стрелку подпиши i со звёздочкой снизу, вторую j со звёздочкой снизу, третью символом границы.",
        "Для пары ($space, $subspace) нужны участок точной последовательности в степени $degree и соединяющий гомоморфизм. Выпиши подряд гомологии подпространства, пространства, пары и подпространства на единицу ниже. У всех групп коэффициенты в абелевой группе $coefficients, у стрелок подписи i со звёздочкой внизу, j со звёздочкой внизу и оператор границы.",
    ), r"H_{$degree}($subspace;$coefficients)\xrightarrow{i_*}H_{$degree}($space;$coefficients)\xrightarrow{j_*}H_{$degree}($space,$subspace;$coefficients)\xrightarrow{\partial}H_{$degree-1}($subspace;$coefficients)"),
    topology("hard", "mayer_vietoris_sequence", {
        "space": symbol("X"), "first": symbol("U"), "second": symbol("V"), "degree": integer(2, 25),
    }, (
        "Открытые $first и $second покрывают $space. Выпиши фрагмент последовательности Майера — Вьеториса от гомологий пересечения в степени $degree до гомологий пересечения на единицу ниже. Подпиши только соединяющую стрелку символом границы, коэффициенты опусти.",
        "Для открытого покрытия $space двумя множествами $first и $second запиши четыре последовательных члена последовательности Майера — Вьеториса, начиная с гомологии пересечения степени $degree. Обозначь соединяющий гомоморфизм через границу, без указания коэффициентов.",
    ), r"H_{$degree}($first\cap $second)\to H_{$degree}($first)\oplus H_{$degree}($second)\to H_{$degree}($space)\xrightarrow{\partial}H_{$degree-1}($first\cap $second)"),
    topology("hard", "suspension_isomorphism", {
        "space": symbol("X"), "degree": integer(2, 45), "coefficients": symbol("G"),
    }, (
        "Для отмеченного пространства $space запиши изоморфизм надстройки: приведённая гомология приведённой надстройки в степени $degree и приведённая гомология исходного пространства на единицу ниже. Коэффициенты возьми в $coefficients.",
        "Нужен изоморфизм для приведённой надстройки над отмеченным пространством $space. Слева поставь приведённую гомологию надстройки степени $degree, справа — соответствующую приведённую гомологию $space, обе с коэффициентами в $coefficients.",
    ), r"\widetilde{H}_{$degree}(\Sigma $space;$coefficients)\cong\widetilde{H}_{$degree-1}($space;$coefficients)"),
    topology("hard", "missing_covering_degree", {
        "map": symbol("p"), "domain": symbol("E"), "base": symbol("B"), "point": symbol("b"),
    }, (
        "Известно только, что $map из $domain в $base — конечнолистное накрытие, а $point — точка базы. Запиши точное число точек над $point. О слоях или числе листов других сведений нет.",
        "Сколько точек в слое над $point у конечнолистного накрытия $map из $domain в $base? Нужна формула с конкретным числом, число листов не указано.",
    )),
)


probability = partial(family, "probability_statistics")
PROBABILITY_FAMILIES = (
    probability("easy", "conditional_probability", {
        "measure": symbol("P"), "event": symbol("A"), "condition": symbol("B"),
    }, (
        "Запиши условную вероятность события $event при условии $condition по мере $measure. Условие имеет положительную вероятность.",
        "Вероятность понимается относительно $measure. Обозначь вероятность $event, если известно, что произошло событие $condition положительной вероятности.",
    ), r"$measure($event\mid $condition)"),
    probability("easy", "expectation", {"measure": symbol("P"), "variable": symbol("X")}, (
        "Запиши математическое ожидание случайной величины $variable по мере $measure, используя букву E с индексом.",
        "Укажи среднее в смысле математического ожидания для величины $variable при законе $measure. Закон напиши под символом ожидания.",
        "Величина $variable интегрируема по $measure. Обозначь её математическое ожидание с индексом вероятностной меры.",
    ), r"\mathbb{E}_{$measure}[$variable]"),
    probability("easy", "variance", {"measure": symbol("Q"), "variable": symbol("Y")}, (
        "Обозначь дисперсию случайной величины $variable относительно вероятностной меры $measure через Var с индексом.",
        "Напиши Var от $variable. Чтобы указать закон распределения, добавь нижний индекс $measure к имени оператора.",
        "Величина $variable имеет конечный второй момент по $measure. Запиши её дисперсию и укажи меру в индексе Var.",
    ), r"\operatorname{Var}_{$measure}($variable)"),
    probability("easy", "covariance", {"measure": symbol("P"), "first": symbol("X"), "second": symbol("Y")}, (
        "Запиши ковариацию $first и $second по мере $measure. Мера должна стоять нижним индексом у Cov.",
        "Случайные величины $first и $second заданы на вероятностном пространстве с мерой $measure. Обозначь их ковариацию через Cov с индексом меры.",
    ), r"\operatorname{Cov}_{$measure}($first,$second)"),
    probability("medium", "bayes_rule", {"measure": symbol("P"), "first": symbol("A"), "second": symbol("B")}, (
        "Запиши формулу Байеса для вероятности $first при условии $second. Используй вероятностную меру $measure, оба события имеют положительную вероятность.",
        "Вырази условную вероятность $first после наблюдения $second через обратную условную и обе безусловные вероятности относительно $measure. Обе безусловные вероятности положительны.",
    ), r"$measure($first\mid $second)=\frac{$measure($second\mid $first)$measure($first)}{$measure($second)}"),
    probability("medium", "binomial_mass", {
        "variable": symbol("X"), "trials": integer(20, 180), "successes": integer(0, 20), "probability": symbol("p"),
    }, (
        "В $trials независимых испытаниях вероятность успеха равна $probability, а $variable — число успехов. Запиши вероятность ровно $successes успехов по биномиальной формуле.",
        "Случайная величина $variable имеет биномиальный закон с числом испытаний $trials и вероятностью успеха $probability. Нужна формула её массы в точке $successes.",
    ), r"\mathbb{P}($variable=$successes)=\binom{$trials}{$successes}$probability^{$successes}(1-$probability)^{$trials-$successes}"),
    probability("medium", "sample_variance", {
        "sample": symbol("n"), "variance": symbol("s"), "values": symbol("x"), "mean": symbol("m"),
    }, (
        "Запиши несмещённую выборочную дисперсию $variance в квадрате для выборки объёма $sample, большего единицы. Значение наблюдения обозначь $values от i, среднее — $mean.",
        "Объём выборки $sample не меньше двух. i-е наблюдение обозначено $values от i, среднее — $mean. Вырази исправленную выборочную дисперсию, обозначив её $variance в квадрате.",
    ), r"$variance^2=\frac{1}{$sample-1}\sum_{i=1}^{$sample}\bigl($values(i)-$mean\bigr)^2"),
    probability("medium", "pearson_population_correlation", {
        "first": symbol("X"), "second": symbol("Y"), "correlation": symbol("r"),
    }, (
        "Запиши коэффициент корреляции Пирсона $correlation между $first и $second через их ковариацию и дисперсии. Дисперсии конечны и строго положительны.",
        "Пусть обе дисперсии $first и $second конечны и ненулевые. Представь корреляцию $correlation как отношение ковариации к квадратному корню из произведения дисперсий.",
    ), r"$correlation=\frac{\operatorname{Cov}($first,$second)}{\sqrt{\operatorname{Var}($first)\operatorname{Var}($second)}}"),
    probability("hard", "total_variance", {"variable": symbol("X"), "condition": symbol("Y"), "measure": symbol("P")}, (
        "Запиши закон полной дисперсии для величины $variable с конечным вторым моментом, обусловливая на случайной величине $condition. Используй $measure нижним индексом во всех ожиданиях и дисперсиях.",
        "Дисперсия $variable конечна. Вырази её через среднее условной дисперсии и дисперсию условного среднего. Условие задаёт $condition, меру $measure укажи индексом в обоих операторах.",
    ), r"\operatorname{Var}_{$measure}($variable)=\mathbb{E}_{$measure}[\operatorname{Var}_{$measure}($variable\mid $condition)]+\operatorname{Var}_{$measure}(\mathbb{E}_{$measure}[$variable\mid $condition])"),
    probability("hard", "standardized_mean_clt", {"mean_function": symbol("M"), "mean": symbol("m"), "scale": symbol("s")}, (
        "Для независимых одинаково распределённых наблюдений со средним $mean и конечным положительным стандартным отклонением $scale среднее первых n обозначено $mean_function от n. Запиши сходимость стандартизованного среднего по распределению к стандартному нормальному закону при n, стремящемся к бесконечности.",
        "Пусть $mean_function от n — среднее n независимых наблюдений одного закона с математическим ожиданием $mean и стандартным отклонением $scale, положительным и конечным. Вырази центральную предельную теорему с нормировкой через корень из n и пределом по распределению при росте n до бесконечности.",
    ), r"\frac{\sqrt{n}\bigl($mean_function(n)-$mean\bigr)}{$scale}\xrightarrow[n\to\infty]{\mathrm{d}}\mathcal{N}(0,1)"),
    probability("hard", "beta_binomial_posterior", {
        "probability": symbol("p"), "success_prior": integer(1, 45), "failure_prior": integer(1, 45),
        "trials": integer(25, 130), "successes": integer(0, 25),
    }, (
        "Параметр Бернулли $probability до наблюдения имеет бета-распределение с параметрами $success_prior и $failure_prior в этом порядке. В $trials испытаниях, независимых при заданном параметре, наблюдалось $successes успехов. Запиши апостериорный закон параметра, обозначив число успехов через K.",
        "Для вероятности успеха $probability взят бета-приор с первым параметром $success_prior и вторым $failure_prior. Объём серии условно независимых испытаний равен $trials, число успехов K равно $successes. Запиши апостериорное распределение $probability при этом условии.",
    ), r"($probability\mid K=$successes)\sim\operatorname{Beta}($success_prior+$successes,\ $failure_prior+$trials-$successes)"),
    probability("hard", "independent_bernoulli_sum", {
        "variable": symbol("S"), "first": symbol("p"), "second": symbol("q"), "measure": symbol("P"),
    }, (
        "Сумма двух независимых бернуллиевских величин обозначена $variable. Их вероятности единицы по мере $measure равны $first и $second. Запиши вероятность того, что сумма равна единице, как сумму вероятностей двух исходов.",
        "По мере $measure два испытания независимы и имеют вероятности успеха $first и $second. Обозначь число успехов через $variable и выпиши вероятность ровно одного успеха, сохранив оба слагаемых.",
    ), r"$measure($variable=1)=$first(1-$second)+(1-$first)$second"),
    probability("hard", "conditional_direction_ambiguous", {
        "measure": symbol("Q"), "first": symbol("C"), "second": symbol("D"),
    }, (
        "Для событий $first и $second положительной вероятности нужна условная вероятность по мере $measure. Записано лишь, что одно событие считается условием для другого. Какое именно — не указано.",
        "События $second и $first имеют положительную вероятность по мере $measure. Нужно воспринять одно как условие, другое как целевое событие, но направление условной вероятности не уточнили.",
    ), alternatives=(r"$measure($first\mid $second)", r"$measure($second\mid $first)")),
)


discrete = partial(family, "discrete_math")
DISCRETE_FAMILIES = (
    discrete("easy", "graph_distance", {"graph": symbol("G"), "first": symbol("u"), "second": symbol("v")}, (
        "Запиши расстояние между вершинами $first и $second в связном невзвешенном графе $graph, поставив граф индексом у d.",
        "Нужен символ для длины кратчайшего пути из $first в $second по связному невзвешенному графу $graph. Используй d с индексом графа.",
    ), r"d_{$graph}($first,$second)"),
    discrete("easy", "vertex_degree", {"graph": symbol("G"), "vertex": symbol("v")}, (
        "Нужно обозначить степень вершины $vertex в неориентированном графе $graph. Используй deg, граф поставь индексом.",
        "Запиши deg от вершины $vertex, уточнив граф $graph нижним индексом оператора.",
        "В простом неориентированном графе $graph есть вершина $vertex. Обозначь её степень через deg с индексом графа.",
    ), r"\deg_{$graph}($vertex)"),
    discrete("easy", "open_neighborhood", {"graph": symbol("H"), "vertex": symbol("u")}, (
        "Обозначь открытое соседство вершины $vertex в простом графе $graph через N с индексом графа.",
        "В графе $graph ищем множество соседей вершины $vertex. Напиши N от этой вершины, граф укажи нижним индексом.",
        "Для вершины $vertex графа $graph нужна запись её открытой окрестности с символом N и индексом графа.",
    ), r"N_{$graph}($vertex)"),
    discrete("easy", "subset_count", {"size": integer(40, 400), "choice": integer(0, 40)}, (
        "Запиши биномиальным коэффициентом число подмножеств размера $choice в множестве из $size элементов.",
        "Из $size различных элементов выбирают $choice без повторений и без учёта порядка. Нужна запись числа вариантов как биномиального коэффициента.",
    ), r"\binom{$size}{$choice}"),
    discrete("medium", "multiset_permutation_count", {
        "first": integer(1, 40), "second": integer(1, 40), "third": integer(1, 40),
    }, (
        "Сколько различных слов можно составить из $first букв A, $second букв B и $third букв C, если использовать все буквы? Запиши через факториалы.",
        "Нужна факториальная запись количества перестановок мультимножества. Кратности трёх различных типов равны $first, $second и $third соответственно.",
    ), r"\frac{($first+$second+$third)!}{$first!\,$second!\,$third!}"),
    discrete("medium", "shared_graph_neighbors", {"graph": symbol("G"), "vertices": symbol("S"), "vertex": symbol("v")}, (
        "В неориентированном графе $graph дано непустое множество вершин $vertices. Запиши множество их общих соседей через пересечение окрестностей N с индексом графа. Переменная $vertex пробегает вершины множества.",
        "Обозначь вершину из непустого подмножества $vertices как $vertex. Найди запись множества вершин, смежных со всеми вершинами этого подмножества неориентированного графа $graph, через пересечение окрестностей.",
    ), r"\bigcap_{$vertex\in $vertices}N_{$graph}($vertex)"),
    discrete("medium", "three_set_inclusion_exclusion", {"first": symbol("A"), "second": symbol("B"), "third": symbol("C")}, (
        "Запиши формулу включений-исключений для мощности объединения конечных множеств $first, $second и $third.",
        "Вырази число элементов в объединении $first, $second и $third через мощности отдельных множеств, всех попарных пересечений и общего пересечения.",
    ), r"|$first\cup $second\cup $third|=|$first|+|$second|+|$third|-|$first\cap $second|-|$first\cap $third|-|$second\cap $third|+|$first\cap $second\cap $third|"),
    discrete("medium", "two_step_weighted_recurrence", {
        "first": integer(1, 20), "second": integer(1, 20), "initial": integer(0, 25), "next": integer(0, 25),
    }, (
        "Опиши последовательность u через рекурсию: для n от двух новый член равен $first, умноженному на предыдущий, плюс $second, умноженному на предшествующий ему. Нулевой член равен $initial, первый — $next.",
        "У последовательности u с числовым нижним индексом начальные члены $initial при n=0 и $next при n=1. Запиши рекуррентное равенство для n не меньше двух. Вес шага назад на один равен $first, а шага назад на два — $second.",
    ), r"u_n=$first u_{n-1}+$second u_{n-2}\quad (n\ge 2),\qquad u_0=$initial,\quad u_1=$next"),
    discrete("hard", "matrix_tree_theorem", {"graph": symbol("G"), "vertex": symbol("v"), "laplacian": symbol("L")}, (
        "В связном простом неориентированном графе $graph найди запись числа остовных деревьев через определитель лапласиана $laplacian с удалённой строкой и столбцом вершины $vertex. Число обозначь тау от графа, удаление — верхним индексом с вершиной в скобках.",
        "В теореме Кирхгофа обозначь число остовных деревьев как тау от $graph и приравняй его к определителю минора лапласиана $laplacian. Удали строку и столбец вершины $vertex и обозначь удаление верхним индексом в круглых скобках.",
    ), r"\tau($graph)=\det\bigl($laplacian^{($vertex)}\bigr)"),
    discrete("hard", "hall_matching_condition", {"graph": symbol("G"), "side": symbol("U"), "subset": symbol("S")}, (
        "Выпиши неравенство Холла для покрытия левой доли $side паросочетанием в конечном двудольном графе $graph. Подмножество доли обозначь $subset, его соседей — через N с индексом графа.",
        "Укажи условие на количество соседей каждого подмножества $subset левой доли $side в теореме Холла для графа $graph. Запиши его с квантором общности и N с индексом графа.",
    ), r"\forall $subset\subseteq $side:\quad |N_{$graph}($subset)|\ge |$subset|"),
    discrete("hard", "ordinary_series_coefficient_convolution", {
        "first": symbol("A"), "second": symbol("B"), "variable": symbol("x"), "degree": integer(1, 50),
    }, (
        "Пусть $first и $second — обыкновенные производящие функции по переменной $variable. Вырази коэффициент степени $degree в их произведении свёрткой коэффициентов. Для извлечения коэффициентов используй квадратные скобки.",
        "Нужна формула для коэффициента при $variable степени $degree в произведении формальных степенных рядов $first и $second. Запиши сумму по k через операторы извлечения коэффициента в квадратных скобках.",
    ), r"[$variable^{$degree}]\bigl($first($variable)$second($variable)\bigr)=\sum_{k=0}^{$degree}[$variable^k]$first($variable)\,[$variable^{$degree-k}]$second($variable)"),
    discrete("hard", "adjacency_power_walk_count", {
        "matrix": symbol("M"), "first": symbol("u"), "second": symbol("v"), "length": integer(3, 40),
    }, (
        "У конечного ориентированного графа матрица смежности обозначена $matrix, строки соответствуют начальным вершинам. Запиши число маршрутов длины $length из вершины $first в вершину $second через элемент степени матрицы.",
        "Число ориентированных маршрутов длины $length из $first в $second нужно выразить с помощью матрицы смежности $matrix. Порядок индексов — сначала начальная вершина, потом конечная. Повторения вершин и рёбер разрешены.",
    ), r"\bigl($matrix^{$length}\bigr)_{$first,$second}"),
    discrete("hard", "missing_adjacency_entries", {"graph": symbol("G"), "size": integer(3, 150), "vertex": symbol("v")}, (
        "Про простой граф $graph известно только, что у него $size вершин и одна из них обозначена $vertex. Выпиши целиком его матрицу смежности с конкретными элементами.",
        "Нужна матрица смежности с нулями и единицами для графа $graph на $size вершинах, среди которых вершина $vertex. Рёбра нигде не заданы.",
    )),
)


logic = partial(family, "logic")
LOGIC_FAMILIES = (
    logic("easy", "biconditional", {"first": symbol("P"), "second": symbol("Q")}, (
        "Запиши, что $first истинно тогда и только тогда, когда истинно $second. Используй знак логической эквивалентности.",
        "Поставь знак логической равносильности между формулами $first и $second.",
        "В одной строке обозначь эквивалентность высказываний $first и $second.",
    ), r"$first\leftrightarrow $second"),
    logic("easy", "implication", {"antecedent": symbol("P"), "consequent": symbol("Q")}, (
        "Запиши импликацию: если верно $antecedent, то верно $consequent.",
        "Высказывание $antecedent является достаточным условием для $consequent. Обозначь это формулой со стрелкой.",
        "Покажи логической стрелкой, что из $antecedent следует $consequent.",
    ), r"$antecedent\to $consequent"),
    logic("easy", "exclusive_disjunction", {"first": symbol("P"), "second": symbol("Q")}, (
        "Нужно выразить, что истинно ровно одно из $first и $second, с помощью плюса в круге.",
        "Запиши исключающее или для высказываний $first и $second. Используй знак плюс в кружке.",
        "Поставь между $first и $second знак исключающей дизъюнкции в виде плюса в окружности.",
    ), r"$first\oplus $second"),
    logic("easy", "negated_disjunction", {"first": symbol("P"), "second": symbol("Q")}, (
        "Вынеси знак отрицания перед скобками. В скобках должна быть дизъюнкция $first и $second.",
        "Пусть неверно, что истинно хотя бы одно из $first и $second. Вырази это одним отрицанием всей дизъюнкции.",
        "Запиши отрицание дизъюнкции $first или $second, оставив отрицание снаружи.",
    ), r"\neg($first\lor $second)"),
    logic("medium", "restricted_unique_existence", {"variable": symbol("x"), "domain": symbol("A"), "predicate": symbol("P")}, (
        "Вырази, что в $domain существует ровно один элемент $variable, удовлетворяющий предикату $predicate. Используй единый квантор существования и единственности.",
        "Для предиката $predicate запиши утверждение о единственности и существовании аргумента $variable из $domain с помощью квантора со знаком восклицания.",
    ), r"\exists!\,$variable\in $domain:\quad $predicate($variable)"),
    logic("medium", "contraposition_equivalence", {"first": symbol("P"), "second": symbol("Q")}, (
        "Запиши эквивалентность импликации из $first в $second её контрапозиции. Обе импликации возьми в скобки.",
        "Покажи одной формулой, что утверждение из $first следует $second равносильно утверждению из отрицания $second следует отрицание $first.",
        "Слева нужна импликация $first влечёт $second, справа её контрапозиция. Соедини их знаком эквивалентности.",
    ), r"($first\to $second)\leftrightarrow(\neg $second\to\neg $first)"),
    logic("medium", "universal_binary_relation", {
        "first": symbol("x"), "second": symbol("y"), "domain": symbol("A"), "codomain": symbol("B"), "relation": symbol("R"),
    }, (
        "Для каждого $first из $domain и каждого $second из $codomain выполняется отношение $relation от первого и второго аргументов. Запиши два квантора и предикат.",
        "Нужно сказать формулой, что отношение $relation истинно на всех парах, где $first лежит в $domain, а $second в $codomain. Используй кванторы общности в этом порядке.",
    ), r"\forall $first\in $domain\;\forall $second\in $codomain:\quad $relation($first,$second)"),
    logic("medium", "modus_ponens_sequent", {"first": symbol("P"), "second": symbol("Q")}, (
        "Запиши модус поненс секвенцией. Посылки: $first и импликация из $first в $second. Заключение: $second. Используй символ выводимости.",
        "Из $first и из импликации $first влечёт $second выводится $second. Запиши формальный вывод, оставив посылки через запятую слева от знака выводимости.",
        "Оформи правило отделения для $first и $second. Слева укажи $first, затем условие из $first в $second, справа от знака выводимости поставь вывод.",
    ), r"$first,\; $first\to $second\vdash $second"),
    logic("hard", "skolem_function", {
        "first": symbol("x"), "second": symbol("y"), "third": symbol("z"), "relation": symbol("R"), "function": symbol("f"),
    }, (
        "Перепиши в сколемовской форме утверждение: для всех $first существует $second такое, что для всех $third верно $relation от $first, $second, $third. Используй новую сколемовскую функцию $function и оставь явные кванторы общности.",
        "Вынесенные кванторы в формуле с предикатом $relation от $first, $second, $third идут в порядке: для всех $first, существует $second, для всех $third. Замени переменную существования новой сколемовской функцией $function и выпиши итоговую формулу с оставшимися кванторами.",
    ), r"\forall $first\;\forall $third\; $relation($first,$function($first),$third)"),
    logic("hard", "distributive_cnf", {"first": symbol("P"), "second": symbol("Q"), "third": symbol("R")}, (
        "Преобразуй в конъюнктивную нормальную форму дизъюнкцию высказывания $first и конъюнкции $second с $third. Запиши полученную формулу.",
        "Есть формула: $first или оба из $second и $third. Примени распределительный закон так, чтобы снаружи осталась конъюнкция, и выпиши результат.",
    ), r"($first\lor $second)\land($first\lor $third)"),
    logic("hard", "nested_quantifier_negation", {
        "first": symbol("x"), "second": symbol("y"), "domain": symbol("A"), "codomain": symbol("B"), "relation": symbol("R"),
    }, (
        "Отрицай утверждение, что каждому $first из $domain соответствует хотя бы один $second из $codomain с отношением $relation от этих двух аргументов. Отрицание поставь непосредственно перед предикатом, протолкнув через оба квантора.",
        "Неверно, что для всякого $first из $domain найдётся $second из $codomain, для которого верно $relation от $first и $second. Запиши это без отрицания перед кванторами.",
    ), r"\exists $first\in $domain\;\forall $second\in $codomain:\quad\neg $relation($first,$second)"),
    logic("hard", "relational_transitivity", {"domain": symbol("A"), "relation": symbol("R"), "first": symbol("x"), "second": symbol("y"), "third": symbol("z")}, (
        "Запиши аксиому транзитивности бинарного отношения $relation на $domain. Пользуйся предикатной записью и общим квантором для $first, $second и $third.",
        "Для отношения $relation на $domain нужна формула: если $first связан с $second и $second связан с $third, то $first связан с $third. Начни с квантора общности по всем трём элементам.",
    ), r"\forall $first,$second,$third\in $domain:\quad\bigl($relation($first,$second)\land $relation($second,$third)\bigr)\to $relation($first,$third)"),
    logic("hard", "negation_scope_ambiguous", {"first": symbol("S"), "second": symbol("T")}, (
        "В записи словами стоит «не $first или $second». Скобки потерялись, а по контексту неизвестно, относится ли не ко всей дизъюнкции или только к первому высказыванию.",
        "Нужна запись логического выражения из обрывка «не $first или $second». Уточнить область действия отрицания нельзя: им могли охватить оба высказывания вместе либо только $first.",
        "Автор надиктовал «не $first или $second» без пауз и скобок. Одинаково допустимы две области отрицания: только $first и всё выражение с «или».",
    ), alternatives=(r"\neg($first\lor $second)", r"(\neg $first)\lor $second")),
)


category = partial(family, "category_theory")
CATEGORY_FAMILIES = (
    category("easy", "hom_set", {"category": symbol("C"), "domain": symbol("X"), "codomain": symbol("Y")}, (
        "Запиши множество морфизмов из $domain в $codomain в категории $category. Категорию поставь индексом при Hom.",
        "Нужно обозначить все стрелки от объекта $domain к объекту $codomain через Hom. Используй каллиграфическую букву категории $category в индексе.",
    ), r"\operatorname{Hom}_{\mathcal{$category}}($domain,$codomain)"),
    category("easy", "identity_in_endomorphisms", {"category": symbol("D"), "object": symbol("Y")}, (
        "Для объекта $object категории $category запиши принадлежность его тождественного морфизма множеству эндоморфизмов. Используй id и Hom с каллиграфическим индексом категории.",
        "Тождественная стрелка из $object в себя рассматривается в категории $category. Выпиши принадлежность id объекта соответствующему множеству Hom с индексом категории.",
        "Запиши формулой, что тождественный морфизм объекта $object входит в набор морфизмов объекта в себя в категории $category. Обозначь его id, набор — Hom с индексом категории.",
    ), r"\operatorname{id}_{$object}\in\operatorname{Hom}_{\mathcal{$category}}($object,$object)"),
    category("easy", "morphism_composition", {
        "first": symbol("f"), "second": symbol("g"), "domain": symbol("X"), "middle": symbol("Y"), "codomain": symbol("Z"),
    }, (
        "Морфизм $first идёт из $domain в $middle, а $second из $middle в $codomain. Запиши их композицию вместе с типом.",
        "Объект $domain сначала переходит в $middle по $first, затем в $codomain по $second. Соедини стрелки знаком композиции и укажи начало и конец составной стрелки.",
    ), r"$second\circ $first:$domain\to $codomain"),
    category("easy", "functor_on_morphism", {"functor": symbol("F"), "map": symbol("f"), "domain": symbol("X"), "codomain": symbol("Y")}, (
        "Ковариантный функтор $functor применяют к стрелке $map из $domain в $codomain. Запиши полученную стрелку вместе с начальным и конечным объектами.",
        "Для морфизма $map с областью $domain и кообластью $codomain напиши его образ под действием ковариантного функтора $functor. Укажи тип образа.",
    ), r"$functor($map):$functor($domain)\to $functor($codomain)"),
    category("medium", "natural_transformation_component", {
        "transformation": symbol("a"), "first": symbol("F"), "second": symbol("G"), "object": symbol("X"),
    }, (
        "Есть естественное преобразование $transformation из функтора $first в $second. Запиши его компоненту на объекте $object с источником и целью. Индекс объекта ставь ко всему обозначению преобразования.",
        "У естественного преобразования $transformation из $first в $second нужна стрелка для объекта $object. Обозначь её нижним индексом объекта и покажи тип.",
    ), r"{$transformation}_{$object}:$first($object)\to $second($object)"),
    category("medium", "product_pairing", {
        "domain": symbol("T"), "first": symbol("X"), "second": symbol("Y"), "left_map": symbol("a"), "right_map": symbol("b"),
    }, (
        "В категории есть произведение $first и $second. Стрелки $left_map и $right_map идут из $domain в первый и второй множители соответственно. Запиши индуцированный морфизм с парой в угловых скобках и укажи его тип.",
        "Построй запись стрелки из $domain в произведение $first на $second, компоненты которой $left_map в $first и $right_map в $second. Используй угловые скобки и обозначь область и кообласть.",
    ), r"\langle $left_map,$right_map\rangle:$domain\to $first\times $second"),
    category("medium", "inverse_identities", {"first": symbol("f"), "second": symbol("g"), "domain": symbol("X"), "codomain": symbol("Y")}, (
        "Стрелка $first идёт из $domain в $codomain, а $second обратно. Запиши два равенства для взаимной обратности, начиная с тождественного морфизма $domain в правой части.",
        "Нужны два условия, что морфизмы $first из $domain в $codomain и $second из $codomain в $domain обратны. Приравняй обе композиции к соответствующим id, начни с композиции, действующей на $domain.",
    ), r"$second\circ $first=\operatorname{id}_{$domain},\qquad $first\circ $second=\operatorname{id}_{$codomain}"),
    category("medium", "contravariant_functor_on_morphism", {
        "functor": symbol("F"), "map": symbol("f"), "domain": symbol("X"), "codomain": symbol("Y"),
    }, (
        "Стрелку $map из $domain в $codomain преобразуй контравариантным функтором $functor. Запиши образ вместе с его типом.",
        "Предпучок $functor контравариантен. Укажи, какую стрелку он сопоставляет морфизму $map из $domain в $codomain, с начальным и конечным объектами образа.",
    ), r"$functor($map):$functor($codomain)\to $functor($domain)"),
    category("hard", "naturality_square", {
        "transformation": symbol("a"), "first": symbol("F"), "second": symbol("G"),
        "map": symbol("f"), "domain": symbol("X"), "codomain": symbol("Y"),
    }, (
        "Для естественного преобразования $transformation из $first в $second и стрелки $map из $domain в $codomain запиши равенство композиций в квадрате естественности. В левой части пройди сначала по компоненте на $domain.",
        "Покажи естественность $transformation между функторами $first и $second на морфизме $map из $domain в $codomain. Запиши коммутативность квадрата равенством. Слева первым шагом возьми компоненту у $domain.",
    ), r"$second($map)\circ {$transformation}_{$domain}={$transformation}_{$codomain}\circ $first($map)"),
    category("hard", "yoneda_presheaf", {"category": symbol("C"), "object": symbol("X"), "presheaf": symbol("F")}, (
        "Пусть $presheaf — предпучок множеств на категории $category, а $object — её объект. Запиши изоморфизм Йонеды от множества естественных преобразований из представимого Hom от переменного объекта в $object. Используй дефис как место переменного аргумента и каллиграфическую букву для категории в индексе.",
        "Нужна формула леммы Йонеды для предпучка $presheaf на $category в объекте $object. Слева запиши Nat от представимого предпучка Hom из переменного объекта в $object и данного предпучка, справа — значение $presheaf на $object.",
    ), r"\operatorname{Nat}(\operatorname{Hom}_{\mathcal{$category}}(-,$object),$presheaf)\cong $presheaf($object)"),
    category("hard", "pullback_universal_morphism", {
        "pullback": symbol("P"), "domain": symbol("T"), "first": symbol("a"), "second": symbol("b"),
        "projection_first": symbol("p"), "projection_second": symbol("q"), "lift": symbol("u"),
    }, (
        "Расслоенное произведение $pullback имеет первую проекцию $projection_first и вторую $projection_second. Стрелки $first и $second из $domain в цели этих проекций согласованы над базой. Вырази существование единственной стрелки $lift в $pullback с нужными композициями по порядку проекций.",
        "Напиши часть универсального свойства пулбэка $pullback. Для согласованных стрелок $first и $second с общим источником $domain нужна единственная $lift, у которой композиции с проекциями $projection_first и $projection_second возвращают первую и вторую заданные стрелки соответственно.",
    ), r"\exists!\,$lift:$domain\to $pullback:\quad $projection_first\circ $lift=$first\;\land\; $projection_second\circ $lift=$second"),
    category("hard", "adjunction_hom_isomorphism", {
        "source_category": symbol("C"), "target_category": symbol("D"), "left": symbol("F"), "right": symbol("G"),
        "domain": symbol("X"), "codomain": symbol("Y"),
    }, (
        "Функтор $left из категории $source_category в $target_category левосопряжён к $right. Объект $domain лежит в $source_category, объект $codomain в $target_category. Запиши естественную биекцию множеств Hom, поставив слева множество морфизмов в $target_category.",
        "Пусть $left и $right — соответственно левый и правый функторы сопряжения между $source_category и $target_category. Для $domain из первой категории и $codomain из второй выпиши сопряжённый изоморфизм Hom с каллиграфическими индексами категорий. Слева начни с морфизмов из образа $domain.",
    ), r"\operatorname{Hom}_{\mathcal{$target_category}}($left($domain),$codomain)\cong\operatorname{Hom}_{\mathcal{$source_category}}($domain,$right($codomain))"),
    category("hard", "endomorphism_order_ambiguous", {
        "first": symbol("s"), "second": symbol("t"), "object": symbol("X"),
    }, (
        "Даны эндоморфизмы $first и $second одного объекта $object. В заметке сказано написать композицию этих двух стрелок, но порядок применения утрачен. О коммутативности ничего не известно. Укажи полную типизацию допустимых записей.",
        "Для объекта $object заданы стрелки $first и $second из него в себя. Нужна их композиция вместе с типом, но неясно, какую стрелку надо применить первой. Обе версии подходят, равенство между ними не задано.",
    ), alternatives=(r"$first\circ $second:$object\to $object", r"$second\circ $first:$object\to $object")),
)


FAMILIES = TOPOLOGY_FAMILIES + PROBABILITY_FAMILIES + DISCRETE_FAMILIES + LOGIC_FAMILIES + CATEGORY_FAMILIES
