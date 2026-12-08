"""مولّد تلقائياً — مكتبة chytorch_rxnmap_synplan لـ APL.

مكتبة chytorch للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية chytorch، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

CHYTORCH_RXNMAP_SYNPLAN_FUNCS = {
    "تشيتورتش_ن_ترانسفورمير_اتينتيون_جرافورمير_جرافورمير_اتينتيون": "chytorch.nn.transformer.attention.graphormer.GraphormerAttention",
    "تشيتورتش_ن_ترانسفورمير_اتينتيون_جرافورمير_جرافورمير_اتينتيون_فوروارد": "chytorch.nn.transformer.attention.graphormer.GraphormerAttention.forward",
    "تشيتورتش_ن_ترانسفورمير_ينكودير_L_لا_MAMLP": "chytorch.nn.transformer.encoder.LLaMAMLP",
    "تشيتورتش_ن_ترانسفورمير_ينكودير_L_لا_MAMLP_فوروارد": "chytorch.nn.transformer.encoder.LLaMAMLP.forward",
    "تشيتورتش_ن_ترانسفورمير_ينكودير_MLP": "chytorch.nn.transformer.encoder.MLP",
    "تشيتورتش_ن_ترانسفورمير_ينكودير_MLP_فوروارد": "chytorch.nn.transformer.encoder.MLP.forward",
    "تشيتورتش_ن_ترانسفورمير_ينكودير_ينكودير_لير": "chytorch.nn.transformer.encoder.EncoderLayer",
    "تشيتورتش_ن_ترانسفورمير_ينكودير_ينكودير_لير_فوروارد": "chytorch.nn.transformer.encoder.EncoderLayer.forward",
    "تشيتورتش_ن_ريكتيون_ريكتيون_ينكودير": "chytorch.nn.reaction.ReactionEncoder",
    "تشيتورتش_ن_ريكتيون_ريكتيون_ينكودير_فوروارد": "chytorch.nn.reaction.ReactionEncoder.forward",
    "تشيتورتش_ن_سليسير_سليسير": "chytorch.nn.slicer.Slicer",
    "تشيتورتش_ن_سليسير_سليسير_فوروارد": "chytorch.nn.slicer.Slicer.forward",
    "تشيتورتش_ن_فوتينج_بيناري_بيناري_فوتينج_كلاسيفير": "chytorch.nn.voting.binary.BinaryVotingClassifier",
    "تشيتورتش_ن_فوتينج_بيناري_بيناري_فوتينج_كلاسيفير_بريديكت": "chytorch.nn.voting.binary.BinaryVotingClassifier.predict",
    "تشيتورتش_ن_فوتينج_بيناري_بيناري_فوتينج_كلاسيفير_بريديكت_بروبا": "chytorch.nn.voting.binary.BinaryVotingClassifier.predict_proba",
    "تشيتورتش_ن_فوتينج_ريجريسور_فوتينج_ريجريسور": "chytorch.nn.voting.regressor.VotingRegressor",
    "تشيتورتش_ن_فوتينج_ريجريسور_فوتينج_ريجريسور_بريديكت": "chytorch.nn.voting.regressor.VotingRegressor.predict",
    "تشيتورتش_ن_فوتينج_ريجريسور_فوتينج_ريجريسور_فوروارد": "chytorch.nn.voting.regressor.VotingRegressor.forward",
    "تشيتورتش_ن_فوتينج_ريجريسور_فوتينج_ريجريسور_لوس": "chytorch.nn.voting.regressor.VotingRegressor.loss",
    "تشيتورتش_ن_فوتينج_كلاسيفير_فوتينج_كلاسيفير": "chytorch.nn.voting.classifier.VotingClassifier",
    "تشيتورتش_ن_فوتينج_كلاسيفير_فوتينج_كلاسيفير_بريديكت": "chytorch.nn.voting.classifier.VotingClassifier.predict",
    "تشيتورتش_ن_فوتينج_كلاسيفير_فوتينج_كلاسيفير_بريديكت_بروبا": "chytorch.nn.voting.classifier.VotingClassifier.predict_proba",
    "تشيتورتش_ن_فوتينج_كلاسيفير_فوتينج_كلاسيفير_فوروارد": "chytorch.nn.voting.classifier.VotingClassifier.forward",
    "تشيتورتش_ن_فوتينج_كلاسيفير_فوتينج_كلاسيفير_لوس": "chytorch.nn.voting.classifier.VotingClassifier.loss",
    "تشيتورتش_ن_لورا_لينير_لينير": "chytorch.nn.lora.linear.Linear",
    "تشيتورتش_ن_لورا_لينير_لينير_فعّل_لورا": "chytorch.nn.lora.linear.Linear.activate_lora",
    "تشيتورتش_ن_لورا_لينير_لينير_فوروارد": "chytorch.nn.lora.linear.Linear.forward",
    "تشيتورتش_ن_لورا_لينير_لينير_ميرج_لورا": "chytorch.nn.lora.linear.Linear.merge_lora",
    "تشيتورتش_ن_لورا_لينير_لينير_يكسترا_ريبر": "chytorch.nn.lora.linear.Linear.extra_repr",
    "تشيتورتش_ن_لورا_يمبيدينج_يمبيدينج": "chytorch.nn.lora.embedding.Embedding",
    "تشيتورتش_ن_لورا_يمبيدينج_يمبيدينج_فعّل_لورا": "chytorch.nn.lora.embedding.Embedding.activate_lora",
    "تشيتورتش_ن_لورا_يمبيدينج_يمبيدينج_فوروارد": "chytorch.nn.lora.embedding.Embedding.forward",
    "تشيتورتش_ن_لورا_يمبيدينج_يمبيدينج_ميرج_لورا": "chytorch.nn.lora.embedding.Embedding.merge_lora",
    "تشيتورتش_ن_لورا_يمبيدينج_يمبيدينج_يكسترا_ريبر": "chytorch.nn.lora.embedding.Embedding.extra_repr",
    "تشيتورتش_ن_لوسيس_MSLE_لوس": "chytorch.nn.losses.MSLELoss",
    "تشيتورتش_ن_لوسيس_MSLE_لوس_فوروارد": "chytorch.nn.losses.MSLELoss.forward",
    "تشيتورتش_ن_لوسيس_سينسوريد_لوس": "chytorch.nn.losses.CensoredLoss",
    "تشيتورتش_ن_لوسيس_سينسوريد_لوس_فوروارد": "chytorch.nn.losses.CensoredLoss.forward",
    "تشيتورتش_ن_لوسيس_ماسكيد_نا_N_لوس": "chytorch.nn.losses.MaskedNaNLoss",
    "تشيتورتش_ن_لوسيس_ماسكيد_نا_N_لوس_فوروارد": "chytorch.nn.losses.MaskedNaNLoss.forward",
    "تشيتورتش_ن_لوسيس_مولتي_تاسك_لوس": "chytorch.nn.losses.MultiTaskLoss",
    "تشيتورتش_ن_لوسيس_مولتي_تاسك_لوس_فوروارد": "chytorch.nn.losses.MultiTaskLoss.forward",
    "تشيتورتش_ن_موليكول_ينكودير_موليكول_ينكودير": "chytorch.nn.molecule.encoder.MoleculeEncoder",
    "تشيتورتش_ن_موليكول_ينكودير_موليكول_ينكودير_فوروارد": "chytorch.nn.molecule.encoder.MoleculeEncoder.forward",
    "تشيتورتش_وتيلس_بيانات_ريكتيون_ينكودير_ريكتيون_ينكودير_بيانات_باتش": "chytorch.utils.data.reaction.encoder.ReactionEncoderDataBatch",
    "تشيتورتش_وتيلس_بيانات_ريكتيون_ينكودير_ريكتيون_ينكودير_بيانات_باتش_إلى": "chytorch.utils.data.reaction.encoder.ReactionEncoderDataBatch.to",
    "تشيتورتش_وتيلس_بيانات_ريكتيون_ينكودير_ريكتيون_ينكودير_بيانات_باتش_كبو": "chytorch.utils.data.reaction.encoder.ReactionEncoderDataBatch.cpu",
    "تشيتورتش_وتيلس_بيانات_ريكتيون_ينكودير_ريكتيون_ينكودير_بيانات_باتش_كودا": "chytorch.utils.data.reaction.encoder.ReactionEncoderDataBatch.cuda",
    "تشيتورتش_وتيلس_بيانات_ريكتيون_ينكودير_ريكتيون_ينكودير_بيانات_بوينت": "chytorch.utils.data.reaction.encoder.ReactionEncoderDataPoint",
    "تشيتورتش_وتيلس_بيانات_ريكتيون_ينكودير_ريكتيون_ينكودير_داتاسيت": "chytorch.utils.data.reaction.encoder.ReactionEncoderDataset",
    "تشيتورتش_وتيلس_بيانات_ريكتيون_ينكودير_ريكتيون_ينكودير_داتاسيت_حجم": "chytorch.utils.data.reaction.encoder.ReactionEncoderDataset.size",
    "تشيتورتش_وتيلس_بيانات_ريكتيون_ينكودير_كولات_ينكوديد_ريكتيونس": "chytorch.utils.data.reaction.encoder.collate_encoded_reactions",
    "تشيتورتش_وتيلس_بيانات_سامبلير_ديستريبوتيد_ستروكتور_سامبلير": "chytorch.utils.data.sampler.DistributedStructureSampler",
    "تشيتورتش_وتيلس_بيانات_سامبلير_ديستريبوتيد_ستروكتور_سامبلير_ضبط_يبوتش": "chytorch.utils.data.sampler.DistributedStructureSampler.set_epoch",
    "تشيتورتش_وتيلس_بيانات_سامبلير_ستروكتور_سامبلير": "chytorch.utils.data.sampler.StructureSampler",
    "تشيتورتش_وتيلس_بيانات_سميليس_سميليس_داتاسيت": "chytorch.utils.data.smiles.SMILESDataset",
    "تشيتورتش_وتيلس_بيانات_سميليس_سميليس_داتاسيت_حجم": "chytorch.utils.data.smiles.SMILESDataset.size",
    "تشيتورتش_وتيلس_بيانات_ضرب_ضرب_داتاسيت": "chytorch.utils.data.product.ProductDataset",
    "تشيتورتش_وتيلس_بيانات_ضرب_ضرب_داتاسيت_حجم": "chytorch.utils.data.product.ProductDataset.size",
    "تشيتورتش_وتيلس_بيانات_لمدب_LMDB_مابير": "chytorch.utils.data.lmdb.LMDBMapper",
    "تشيتورتش_وتيلس_بيانات_لمدب_LMDB_مابير_حجم": "chytorch.utils.data.lmdb.LMDBMapper.size",
    "تشيتورتش_وتيلس_بيانات_موليكول_دومي_ثياكاليكس_ن_ارين_داتاسيت": "chytorch.utils.data.molecule.dummy.thiacalix_n_arene_dataset",
    "تشيتورتش_وتيلس_بيانات_موليكول_ردكيت_RD_كيت_كونفورمير_داتاسيت": "chytorch.utils.data.molecule.rdkit.RDKitConformerDataset",
    "تشيتورتش_وتيلس_بيانات_موليكول_ردكيت_RD_كيت_كونفورمير_داتاسيت_حجم": "chytorch.utils.data.molecule.rdkit.RDKitConformerDataset.size",
    "تشيتورتش_وتيلس_بيانات_موليكول_ردكيت_جينيرات": "chytorch.utils.data.molecule.rdkit.generate",
    "تشيتورتش_وتيلس_بيانات_موليكول_كونفورمير_كولات_كونفورميرس": "chytorch.utils.data.molecule.conformer.collate_conformers",
    "تشيتورتش_وتيلس_بيانات_موليكول_كونفورمير_كونفورمير_بيانات_باتش": "chytorch.utils.data.molecule.conformer.ConformerDataBatch",
    "تشيتورتش_وتيلس_بيانات_موليكول_كونفورمير_كونفورمير_بيانات_باتش_إلى": "chytorch.utils.data.molecule.conformer.ConformerDataBatch.to",
    "تشيتورتش_وتيلس_بيانات_موليكول_كونفورمير_كونفورمير_بيانات_باتش_كبو": "chytorch.utils.data.molecule.conformer.ConformerDataBatch.cpu",
    "تشيتورتش_وتيلس_بيانات_موليكول_كونفورمير_كونفورمير_بيانات_باتش_كودا": "chytorch.utils.data.molecule.conformer.ConformerDataBatch.cuda",
    "تشيتورتش_وتيلس_بيانات_موليكول_كونفورمير_كونفورمير_بيانات_بوينت": "chytorch.utils.data.molecule.conformer.ConformerDataPoint",
    "تشيتورتش_وتيلس_بيانات_موليكول_كونفورمير_كونفورمير_داتاسيت": "chytorch.utils.data.molecule.conformer.ConformerDataset",
    "تشيتورتش_وتيلس_بيانات_موليكول_كونفورمير_كونفورمير_داتاسيت_جينيراتور": "chytorch.utils.data.molecule.conformer.ConformerDataset.generator",
    "تشيتورتش_وتيلس_بيانات_موليكول_كونفورمير_كونفورمير_داتاسيت_حجم": "chytorch.utils.data.molecule.conformer.ConformerDataset.size",
    "تشيتورتش_وتيلس_بيانات_موليكول_ينكودير_كولات_موليكوليس": "chytorch.utils.data.molecule.encoder.collate_molecules",
    "تشيتورتش_وتيلس_بيانات_موليكول_ينكودير_موليكول_بيانات_باتش": "chytorch.utils.data.molecule.encoder.MoleculeDataBatch",
    "تشيتورتش_وتيلس_بيانات_موليكول_ينكودير_موليكول_بيانات_باتش_إلى": "chytorch.utils.data.molecule.encoder.MoleculeDataBatch.to",
    "تشيتورتش_وتيلس_بيانات_موليكول_ينكودير_موليكول_بيانات_باتش_كبو": "chytorch.utils.data.molecule.encoder.MoleculeDataBatch.cpu",
    "تشيتورتش_وتيلس_بيانات_موليكول_ينكودير_موليكول_بيانات_باتش_كودا": "chytorch.utils.data.molecule.encoder.MoleculeDataBatch.cuda",
    "تشيتورتش_وتيلس_بيانات_موليكول_ينكودير_موليكول_بيانات_بوينت": "chytorch.utils.data.molecule.encoder.MoleculeDataPoint",
    "تشيتورتش_وتيلس_بيانات_موليكول_ينكودير_موليكول_داتاسيت": "chytorch.utils.data.molecule.encoder.MoleculeDataset",
    "تشيتورتش_وتيلس_بيانات_موليكول_ينكودير_موليكول_داتاسيت_حجم": "chytorch.utils.data.molecule.encoder.MoleculeDataset.size",
    "تشيتورتش_وتيلس_بيانات_ونباك_بيكل_ونباك": "chytorch.utils.data.unpack.PickleUnpack",
    "تشيتورتش_وتيلس_بيانات_ونباك_بيكل_ونباك_حجم": "chytorch.utils.data.unpack.PickleUnpack.size",
    "تشيتورتش_وتيلس_بيانات_ونباك_تينسور_ونباك": "chytorch.utils.data.unpack.TensorUnpack",
    "تشيتورتش_وتيلس_بيانات_ونباك_تينسور_ونباك_حجم": "chytorch.utils.data.unpack.TensorUnpack.size",
    "تشيتورتش_وتيلس_بيانات_ونباك_جسون_ونباك": "chytorch.utils.data.unpack.JsonUnpack",
    "تشيتورتش_وتيلس_بيانات_ونباك_جسون_ونباك_حجم": "chytorch.utils.data.unpack.JsonUnpack.size",
    "تشيتورتش_وتيلس_بيانات_ونباك_ديكود": "chytorch.utils.data.unpack.Decode",
    "تشيتورتش_وتيلس_بيانات_ونباك_ديكود_حجم": "chytorch.utils.data.unpack.Decode.size",
    "تشيتورتش_وتيلس_بيانات_ونباك_ديكومبريس": "chytorch.utils.data.unpack.Decompress",
    "تشيتورتش_وتيلس_بيانات_ونباك_ديكومبريس_حجم": "chytorch.utils.data.unpack.Decompress.size",
    "تشيتورتش_وتيلس_بيانات_ونباك_ديكومبريس_ديكومبريس": "chytorch.utils.data.unpack.Decompress.decompress",
    "تشيتورتش_وتيلس_بيانات_ونباك_ستروكت_ونباك": "chytorch.utils.data.unpack.StructUnpack",
    "تشيتورتش_وتيلس_بيانات_ونباك_ستروكت_ونباك_حجم": "chytorch.utils.data.unpack.StructUnpack.size",
}

CHYTORCH_RXNMAP_SYNPLAN_CONSTS = {
}

IMPORT_MODULES = ['chytorch', 'chytorch.nn.lora.embedding', 'chytorch.nn.lora.linear', 'chytorch.nn.losses', 'chytorch.nn.molecule.encoder', 'chytorch.nn.reaction', 'chytorch.nn.slicer', 'chytorch.nn.transformer.attention.graphormer', 'chytorch.nn.transformer.encoder', 'chytorch.nn.voting.binary', 'chytorch.nn.voting.classifier', 'chytorch.nn.voting.regressor', 'chytorch.utils.data.lmdb', 'chytorch.utils.data.molecule.conformer', 'chytorch.utils.data.molecule.dummy', 'chytorch.utils.data.molecule.encoder', 'chytorch.utils.data.molecule.rdkit', 'chytorch.utils.data.product', 'chytorch.utils.data.reaction.encoder', 'chytorch.utils.data.sampler', 'chytorch.utils.data.smiles', 'chytorch.utils.data.unpack']
IMPORT_CHECK = r"(?<![\w.])(?:chytorch)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

CHYTORCH_RXNMAP_SYNPLAN_HELP = [
    "# chytorch_rxnmap_synplan - مكتبة chytorch للغة APL",
]

_CHYTORCH_RXNMAP_SYNPLAN_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _chytorch_rxnmap_synplan_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in CHYTORCH_RXNMAP_SYNPLAN_CONSTS:
        return CHYTORCH_RXNMAP_SYNPLAN_CONSTS[word]
    if word in CHYTORCH_RXNMAP_SYNPLAN_FUNCS:
        return CHYTORCH_RXNMAP_SYNPLAN_FUNCS[word] + (open_paren or "")
    return match.group(0)


def CHYTORCH_RXNMAP_SYNPLAN_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _CHYTORCH_RXNMAP_SYNPLAN_TOKEN.sub(_chytorch_rxnmap_synplan_replace, text)
